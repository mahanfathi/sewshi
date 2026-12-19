"""Small helpers around docker, systemd, /proc and the secrets file."""

import json
import os
from pathlib import Path
import pwd
import re
import shlex
import subprocess
import urllib.error
import urllib.request

from .registry import ENV_FILE


def run(cmd, check=True, capture=True, **kwargs):
    return subprocess.run(cmd, check=check, text=True, capture_output=capture, **kwargs)


def username():
    return pwd.getpwuid(os.getuid()).pw_name


def docker_cmd(*args):
    """A docker argv that works even in sessions started before the docker group was added."""
    if os.access("/var/run/docker.sock", os.W_OK):
        return ["docker", *args]
    return ["sg", "docker", "-c", shlex.join(["docker", *args])]


def docker(*args, check=True, capture=True):
    return run(docker_cmd(*args), check=check, capture=capture)


def systemctl(*args, check=True):
    return run(["systemctl", "--user", *args], check=check)


def meminfo():
    """/proc/meminfo in GiB."""
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, rest = line.split(":", 1)
        values[key] = int(rest.split()[0]) / 1024**2
    return values


def secrets(path=None):
    """Read KEY=VALUE pairs from the secrets file. Callers must never print the values."""
    if path is None:
        path = ENV_FILE
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `sewshi init` first.")
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return {k.strip(): v.strip() for k, v in pairs if not k.lstrip().startswith("#")}


def api_key():
    """The file wins over a possibly stale exported copy; laptops only have the variable."""
    return secrets()["SEWSHI_API_KEY"] if ENV_FILE.exists() else os.environ["SEWSHI_API_KEY"]


def http(method, url, body=None, key=None, timeout=30):
    """(status, parsed JSON or text). Never raises on HTTP errors."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
        return 0, str(error)
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode(errors="replace")


def tailscale_status(timeout=5):
    return json.loads(run(["tailscale", "status", "--json"], timeout=timeout).stdout)


def tailnet_hostname(status=None, *, timeout=5):
    """Resolve only when a command needs a tailnet URL. No network lookup during imports."""
    host = os.environ.get("SEWSHI_HOSTNAME")
    if host is None:
        try:
            if status is None:
                status = tailscale_status(timeout=timeout)
            host = status["Self"]["DNSName"]
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
            raise SystemExit("Cannot discover the server hostname. Check `tailscale status` or set SEWSHI_HOSTNAME.") from None
    # This value goes into CORS allowlists, redirects and clients that may send credentials.
    host = host.removesuffix(".").lower() if isinstance(host, str) else ""
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if len(host) > 253 or "." not in host or not all(re.fullmatch(label, part) for part in host.split(".")):
        raise SystemExit("Set SEWSHI_HOSTNAME to the full tailnet DNS name without a scheme, port or path.")
    return host


def tailnet_api_url(*, timeout=5):
    return f"https://{tailnet_hostname(timeout=timeout)}:8443/v1"


def listeners():
    """Local addresses of every listening TCP socket."""
    out = run(["ss", "-ltnH"]).stdout
    return sorted({line.split()[3] for line in out.splitlines() if line.strip()})
