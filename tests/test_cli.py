import argparse
import stat
import subprocess

from sewshi import cli, doctor


def test_doctor_needs_an_actual_nvidia_cdi_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "docker", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(doctor, "CDI_DIRS", (tmp_path / "missing", tmp_path))
    (tmp_path / "nvidia.yaml").mkdir()
    (tmp_path / "other.yaml").touch()
    assert doctor.check_docker()[0] == "FAIL"
    (tmp_path / "nvidia-ctk.yaml").touch()
    assert doctor.check_docker()[0] == "PASS"


def test_init_creates_then_rotates_only_the_key(tmp_path, monkeypatch, capsys):
    env = tmp_path / "sewshi" / "sewshi.env"
    monkeypatch.setattr(cli, "CONFIG", env.parent)
    monkeypatch.setattr(cli, "ENV_FILE", env)
    cli.cmd_init(argparse.Namespace(rotate_key=False))
    first = dict(line.split("=", 1) for line in env.read_text().splitlines())
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    cli.cmd_init(argparse.Namespace(rotate_key=False))  # never overwrites
    assert dict(line.split("=", 1) for line in env.read_text().splitlines()) == first
    cli.cmd_init(argparse.Namespace(rotate_key=True))
    second = dict(line.split("=", 1) for line in env.read_text().splitlines())
    assert second["SEWSHI_API_KEY"] != first["SEWSHI_API_KEY"]
    assert second["WEBUI_SECRET_KEY"] == first["WEBUI_SECRET_KEY"]
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert first["SEWSHI_API_KEY"] not in capsys.readouterr().out
