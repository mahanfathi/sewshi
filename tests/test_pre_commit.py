"""Exercise the real hook with commits in an isolated, disposable repository."""

from pathlib import Path
import random
import shutil
import string
import subprocess

import pytest

from sewshi.registry import REPO


@pytest.fixture
def git(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "git").symlink_to(shutil.which("git"))
    env = {"PATH": str(tools), "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}

    def run(*args, check=True):
        return subprocess.run(["git", *args], cwd=tmp_path, env=env, check=check,
                              text=True, capture_output=True)

    run("init", "-q")
    run("config", "user.name", "Hook test")
    run("config", "user.email", "test@example.com")
    shutil.copytree(REPO / ".githooks", tmp_path / ".githooks")
    run("config", "core.hooksPath", ".githooks")
    return run


@pytest.mark.parametrize("location, name, prefix, length", [
    (".git/tools", "SEWSHI_API_KEY", "sk-sewshi-", 43),
    (".git/tools", "WEBUI_SECRET_KEY", "", 43),
    ("bin", "token", "ghp_", 36),
])
def test_hook_checks_only_the_index_and_redacts_findings(tmp_path, git, location, name, prefix, length):
    scanner = shutil.which(str(REPO / ".git/tools/gitleaks")) or shutil.which("gitleaks")
    if not scanner:
        pytest.skip("Gitleaks is not installed")
    (tmp_path / location).mkdir(exist_ok=True)
    (tmp_path / location / "gitleaks").symlink_to(Path(scanner).resolve())
    # Generate a synthetic pattern only inside the disposable repository.
    marker = prefix + "".join(random.Random(42).choices(string.ascii_letters + string.digits, k=length))
    file = tmp_path / "settings.txt"
    file.write_text("clean\n")
    git("add", file.name)
    file.write_text(f"{name}={marker}\n")
    git("commit", "-m", "Only clean content is staged")
    head = git("rev-parse", "HEAD").stdout

    git("add", file.name)
    file.write_text("clean\n")
    result = git("commit", "-m", "Staged finding", check=False)
    assert result.returncode != 0
    if marker in result.stdout + result.stderr:
        pytest.fail("The hook printed the unredacted finding")
    assert file.name in result.stdout + result.stderr
    assert git("rev-parse", "HEAD").stdout == head


@pytest.mark.parametrize("failure", ["missing", "error", "logged-error"])
def test_scanner_failure_blocks_the_commit(tmp_path, git, failure):
    if failure != "missing":
        scanner = tmp_path / "bin/gitleaks"
        command = "exit 2" if failure == "error" else "echo 'ERR git diff failed' >&2"
        scanner.write_text(f"#!/bin/sh\n{command}\n")
        scanner.chmod(0o700)
    (tmp_path / "settings.txt").write_text("clean\n")
    git("add", "settings.txt")
    result = git("commit", "-m", "Scanner unavailable", check=False)
    assert result.returncode != 0
    assert "gitleaks" in result.stderr.lower()
