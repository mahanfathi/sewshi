"""Push to disposable bare repositories, with every non-file transport disabled."""

import random
import shutil
import string
import subprocess

import pytest

from sewshi.registry import REPO


@pytest.fixture
def git(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_ALLOW_PROTOCOL": "file"}

    def run(*args, check=True):
        return subprocess.run(["git", *args], cwd=tmp_path, env=env, check=check,
                              text=True, capture_output=True)

    run("init", "-q", "-b", "main")
    run("init", "-q", "--bare", "-b", "main", "remote.git")
    run("remote", "add", "origin", str(tmp_path / "remote.git"))
    run("config", "user.name", "Hook test")
    run("config", "user.email", "test@example.com")
    run("commit", "--allow-empty", "-qm", "Base")
    shutil.copytree(REPO / ".githooks", tmp_path / ".githooks")
    run("config", "core.hooksPath", ".githooks")
    return run


@pytest.fixture
def scanner(tmp_path, git):
    binary = shutil.which(str(REPO / ".git/tools/gitleaks")) or shutil.which("gitleaks")
    if not binary:
        pytest.skip("Gitleaks is not installed")
    path = tmp_path / ".git/tools/gitleaks"
    path.parent.mkdir()
    path.symlink_to(binary)


def add_then_remove_marker(git, tmp_path):
    # Simulate a missed pre-commit finding, leaving a clean final tree.
    marker = "".join(random.Random(42).choices(string.ascii_letters + string.digits, k=43))
    file = tmp_path / "settings.txt"
    file.write_text(f"WEBUI_SECRET_KEY={marker}\n")
    git("add", file.name)
    git("commit", "--no-verify", "-qm", "Synthetic finding")
    git("rm", file.name)
    git("commit", "--no-verify", "-qm", "Remove finding")
    return marker


@pytest.mark.parametrize("case", ["first", "update", "new-branch", "branch-and-tag", "merge", "force", "unknown-tip"])
def test_push_scans_intermediate_commits_and_all_refs(git, scanner, tmp_path, case):
    if case != "first":
        git("push", "origin", "main")
    if case == "unknown-tip":
        # Advance the bare remote without fetching the new object into the clone.
        tip = git("--git-dir=remote.git", "-c", "user.name=Remote", "-c", "user.email=remote@example.com",
                  "commit-tree", "main^{tree}", "-p", "main", "-m", "Remote change").stdout.strip()
        git("--git-dir=remote.git", "update-ref", "refs/heads/main", tip)
        assert git("cat-file", "-e", tip, check=False).returncode != 0
    before = git("ls-remote", "origin").stdout
    refs = ["+main"] if case == "unknown-tip" else ["main"]
    if case in ("new-branch", "branch-and-tag"):
        git("switch", "-c", "topic")
        refs = ["topic"]
    if case == "merge":
        git("switch", "-c", "side")
        git("commit", "--allow-empty", "-qm", "Clean side")
        git("switch", "main")
        git("merge", "--no-ff", "--no-commit", "side")
    if case == "force":
        git("switch", "--orphan", "replacement")
        refs = ["+HEAD:refs/heads/main"]
    marker = add_then_remove_marker(git, tmp_path)
    if case == "branch-and-tag":
        git("tag", "-a", "release", "-m", "Annotated tag")
        git("switch", "main")
        git("commit", "--allow-empty", "-qm", "Clean update")
        refs = ["main", "refs/tags/release"]

    result = git("push", "origin", *refs, check=False)
    if marker in result.stdout + result.stderr:
        pytest.fail("The push hook printed the unredacted finding")
    assert result.returncode != 0
    assert "settings.txt" in result.stdout + result.stderr
    assert git("ls-remote", "origin").stdout == before


def test_update_excludes_history_already_on_the_remote(git, scanner, tmp_path):
    add_then_remove_marker(git, tmp_path)
    git("push", "--no-verify", "origin", "main")  # Seed the local bare repo before enforcing checks.
    git("commit", "--allow-empty", "-qm", "Clean update")
    git("push", "origin", "main")
    assert git("ls-remote", "origin", "main").stdout.split()[0] == git("rev-parse", "HEAD").stdout.strip()


@pytest.mark.parametrize("error", ["exit 2", "echo 'ERR git log failed' >&2\nexit 0"])
def test_scanner_errors_block_updates_but_allow_deletions(git, tmp_path, error):
    git("push", "--no-verify", "origin", "HEAD:refs/heads/obsolete")
    binary = tmp_path / ".git/tools/gitleaks"
    binary.parent.mkdir()
    binary.write_text(f"#!/bin/sh\n{error}\n")
    binary.chmod(0o700)
    result = git("push", "origin", "main", check=False)
    assert result.returncode != 0 and "gitleaks" in result.stderr.lower()
    git("push", "origin", "--delete", "obsolete")
    assert not git("ls-remote", "origin").stdout
