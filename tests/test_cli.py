import shutil
import stat
import subprocess

import pytest

from sewshi import cli, doctor
from sewshi.registry import REPO


def test_doctor_needs_an_actual_nvidia_cdi_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "docker", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(doctor, "CDI_DIRS", (tmp_path / "missing", tmp_path))
    (tmp_path / "nvidia.yaml").mkdir()
    (tmp_path / "other.yaml").touch()
    assert doctor.check_docker()[0] == "FAIL"
    (tmp_path / "nvidia-ctk.yaml").touch()
    assert doctor.check_docker()[0] == "PASS"


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "fresh clone"
    repo.mkdir()
    monkeypatch.chdir(tmp_path)
    for name in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "REPO", repo)
    env = tmp_path / "sewshi" / "sewshi.env"
    monkeypatch.setattr(cli, "CONFIG", env.parent)
    monkeypatch.setattr(cli, "ENV_FILE", env)
    return repo


def test_init_creates_then_rotates_only_the_key(checkout, capsys):
    env = cli.ENV_FILE
    cli.main(["init"])  # a source archive has no .git or installer
    first = dict(line.split("=", 1) for line in env.read_text().splitlines())
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    cli.main(["init"])  # never overwrites
    assert dict(line.split("=", 1) for line in env.read_text().splitlines()) == first
    (checkout / ".git").mkdir()  # key rotation must never require the installer
    cli.main(["init", "--rotate-key"])
    second = dict(line.split("=", 1) for line in env.read_text().splitlines())
    assert second["SEWSHI_API_KEY"] != first["SEWSHI_API_KEY"]
    assert second["WEBUI_SECRET_KEY"] == first["WEBUI_SECRET_KEY"]
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert first["SEWSHI_API_KEY"] not in capsys.readouterr().out


@pytest.mark.parametrize("linked", [False, True])
def test_init_installs_hooks_in_the_checkout_even_with_existing_secrets(checkout, linked):
    if linked:
        (checkout / ".git").touch()
    else:
        (checkout / ".git").mkdir()
    installer = checkout / "scripts/install-hooks.sh"
    installer.parent.mkdir()
    installer.write_text("#!/bin/sh\necho installed > .git-hook-test\n")
    installer.chmod(0o700)
    marker = checkout / ".git-hook-test"

    cli.main(["init", "--dev"])
    assert marker.exists() and not cli.ENV_FILE.exists()
    marker.unlink()
    cli.main(["init"])
    assert marker.exists() and cli.ENV_FILE.exists()
    marker.unlink()
    cli.ENV_FILE.write_text("existing settings\n")
    cli.main(["init"])
    assert marker.exists() and cli.ENV_FILE.read_text() == "existing settings\n"


def test_init_preserves_custom_hooks_and_supports_separate_setup(checkout, monkeypatch):
    for directory in ("scripts", ".githooks"):
        (checkout / directory).mkdir()
    for name in ("scripts/install-hooks.sh", ".githooks/pre-commit"):
        shutil.copy(REPO / name, checkout / name)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    config = ["git", "config", "--local", "core.hooksPath"]
    subprocess.run([*config, "custom-hooks"], cwd=checkout, check=True)
    with pytest.raises(SystemExit, match="install-hooks.sh"):
        cli.main(["init"])
    assert not cli.ENV_FILE.exists()
    cli.main(["init", "--secrets-only"])
    assert cli.ENV_FILE.exists()
    assert subprocess.check_output(config, cwd=checkout, text=True).strip() == "custom-hooks"
