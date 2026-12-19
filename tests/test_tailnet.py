"""Discover a host once per render. Offline tests use no real Tailscale or HTTP commands."""

import json
import shutil
import subprocess

import pytest
import yaml

from sewshi import cli, complete, render, system
from sewshi.registry import LOCAL_URL, REPO, load


def test_one_discovered_hostname_drives_both_origins_and_redirects(monkeypatch):
    monkeypatch.delenv("SEWSHI_HOSTNAME")
    calls = []

    def status(cmd, **kwargs):
        calls.append(cmd)
        data = {"Self": {"DNSName": "Test-Box.example.com."}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data))

    monkeypatch.setattr(system, "run", status)
    files = render.files(load())
    assert calls == [["tailscale", "status", "--json"]]
    chat = "https://test-box.example.com"
    router = yaml.safe_load(files[render.LLAMA_SWAP_CONFIG])
    assert router["security"]["cors"]["allowedOrigins"] == [f"{chat}:8443", chat, "http://127.0.0.1:9292"]
    env = yaml.safe_load(files[render.COMPOSE])["services"]["open-webui"]["environment"]
    assert env["WEBUI_URL"] == chat and env["CORS_ALLOW_ORIGIN"].split(";")[0] == chat
    assert f'url={chat}/"' in files[render.REDIRECT / "index.html"]
    assert f'url={chat}:8443/ui/"' in files[render.REDIRECT / "ui" / "index.html"]


@pytest.mark.parametrize("host", ["", "spark", "https://box.example.com", "box.example.com:8443",
                                  "box.example.com/other", "box.example.com\n", "a.b;*", "a..b", "a.-b", "a.b-"])
def test_invalid_hostnames_cannot_enter_configs(host, monkeypatch):
    monkeypatch.setenv("SEWSHI_HOSTNAME", host)
    with pytest.raises(SystemExit, match="SEWSHI_HOSTNAME"):
        system.tailnet_hostname()


def test_local_commands_and_completion_work_without_tailscale(monkeypatch, capsys):
    monkeypatch.delenv("SEWSHI_HOSTNAME")
    calls = []

    def missing(timeout):
        calls.append(timeout)
        raise FileNotFoundError()

    monkeypatch.setattr(system, "tailscale_status", missing)
    cli.main(["api", "--only", "json"])
    assert json.loads(capsys.readouterr().out)["model"] == load().default
    cli.main(["api", "--local", "--only", "curl"])
    cli.main(["client-config", "codex", "--base-url", LOCAL_URL])
    assert LOCAL_URL in capsys.readouterr().out
    assert calls == []
    assert [value for value, _ in complete.urls(None).items] == [LOCAL_URL, complete.TUNNEL_URL]
    assert calls == [0.3]
    with pytest.raises(SystemExit, match="SEWSHI_HOSTNAME"):
        cli.main(["client-config", "codex"])


@pytest.mark.parametrize("generated,legacy,expected", [(2, 2, "generated"), (0, 2, "legacy"), (0, 1, None),
                                                        (1, 2, None), (0, 0, None)])
def test_serve_publishes_only_a_complete_redirect_directory(tmp_path, generated, legacy, expected):
    # PATH contains only these stand-ins, so the script cannot change real Tailscale settings.
    script = tmp_path / "scripts/serve.sh"
    script.parent.mkdir()
    shutil.copy(REPO / "scripts/serve.sh", script)
    (tmp_path / "dirname").symlink_to(shutil.which("dirname"))
    for name, body in (("tailscale", 'echo "$@" >> "$HOME/calls"'), ("jq", "echo 1")):
        stub = tmp_path / name
        stub.write_text("#!/bin/sh\n" + body + "\n")
        stub.chmod(0o700)
    paths = {"generated": tmp_path / ".config/sewshi/generated/redirect", "legacy": tmp_path / "deploy/redirect"}
    for directory, count in ((paths["generated"], generated), (paths["legacy"], legacy)):
        for page in ("index.html", "ui/index.html")[:count]:
            (directory / page).parent.mkdir(parents=True, exist_ok=True)
            (directory / page).touch()
    out = subprocess.run(["/bin/sh", script], capture_output=True, env={"HOME": tmp_path, "PATH": tmp_path})
    commands = (tmp_path / "calls").read_text().splitlines()
    if expected:
        assert out.returncode == 0
        assert [cmd for cmd in commands if "--http=80" in cmd] == [f"serve --bg --yes --http=80 {paths[expected]}"]
    else:
        assert out.returncode != 0 and not any(cmd.startswith("serve ") for cmd in commands)


@pytest.mark.parametrize("url", ["", "http://spark.example.ts.net", "https://other.example",
                                 "https://other.example/path/spark.example.ts.net", "https://user@spark.example.ts.net"])
def test_smoke_refuses_unsafe_destinations_before_invoking_curl(tmp_path, url):
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/sh\necho called >> "$HOME/calls"\n')
    curl.chmod(0o700)
    out = subprocess.run(["/bin/sh", REPO / "scripts/laptop-smoke.sh", url], capture_output=True,
                         env={"HOME": tmp_path, "PATH": tmp_path, "SEWSHI_API_KEY": "test-only-marker"})
    assert out.returncode == 2 and not (tmp_path / "calls").exists()
    assert b"test-only-marker" not in out.stdout + out.stderr


@pytest.mark.parametrize("args", [[], ["https://spark.example.ts.net/"]])
def test_smoke_sends_the_key_only_to_curl_stdin(tmp_path, args):
    # Use a fake curl for every request and only the local text filters needed for streaming.
    curl = tmp_path / "curl"
    curl.write_text(r"""#!/bin/sh
case "$*" in *test-only-marker*) exit 1 ;; esac
case "$*" in
    *"https://spark.example.ts.net/health"*) echo 200; exit ;;
    *"https://spark.example.ts.net:8443/"*) ;;
    *) exit 1 ;;
esac
case "$*" in
    *"-H @-"*) read -r header; [ "$header" = "Authorization: Bearer test-only-marker" ] || exit 1 ;;
    *) echo 401; exit ;;
esac
case "$*" in
    */v1/chat/completions*) echo 'data: {"content":"pong"}'; echo 'data: [DONE]' ;;
    */v1/embeddings*) echo '{"embedding":[0.1]}' ;;
    *) echo 200 ;;
esac
""")
    curl.chmod(0o700)
    for command in ("grep", "sed", "tr"):
        (tmp_path / command).symlink_to(shutil.which(command))
    env = {"PATH": tmp_path, "SEWSHI_API_KEY": "test-only-marker",
           "SEWSHI_HOSTNAME": "ignored.example.ts.net" if args else "spark.example.ts.net"}
    out = subprocess.run(["/bin/sh", REPO / "scripts/laptop-smoke.sh", *args], capture_output=True, env=env)
    assert out.returncode == 0 and b"ALL PASS" in out.stdout
    assert b"test-only-marker" not in out.stdout + out.stderr
