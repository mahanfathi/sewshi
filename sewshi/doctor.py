"""`sewshi doctor`: check the prerequisites and the pins before anything starts."""

import fnmatch
import grp
import os
from pathlib import Path

from .registry import ENV_FILE, HF_CACHE, START_PORT, WEBUI_PORT, load
from .system import docker, listeners, meminfo, run, systemctl, tailscale_status, username

SEWSHI_PORTS = {WEBUI_PORT, 9292, *range(START_PORT, START_PORT + 100)}
CDI_DIRS = (Path("/etc/cdi"), Path("/run/cdi"))


def check_groups():
    docker_group = grp.getgrnam("docker")
    if username() not in docker_group.gr_mem:
        return "FAIL", "you are not in the docker group"
    pid = run(["systemctl", "show", f"user@{os.getuid()}.service", "-p", "MainPID", "--value"]).stdout.strip()
    groups = next(l for l in Path(f"/proc/{pid}/status").read_text().splitlines() if l.startswith("Groups:"))
    if str(docker_group.gr_gid) not in groups.split()[1:]:
        return "WARN", "the user systemd manager predates the docker group (units use sg until a reboot)"
    return "PASS", "docker group active for the shell and the user manager"


def check_docker():
    if docker("info", check=False).returncode:
        return "FAIL", "docker is not reachable"
    if not any(spec.is_file() for directory in CDI_DIRS for spec in directory.glob("nvidia*.yaml")):
        return "FAIL", "no NVIDIA CDI spec in /etc/cdi or /run/cdi"
    return "PASS", "docker reachable, NVIDIA CDI spec present"


def check_images(registry):
    missing = [k for k, ref in registry.images.items()
               if docker("image", "inspect", ref, check=False).returncode]
    return ("WARN", f"not pulled yet: {', '.join(missing)}") if missing else ("PASS", "all pinned images present")


def check_ports():
    """Each sewshi port must be free or held by the sewshi piece that owns it."""
    router = systemctl("is-active", "sewshi-llama-swap.service", check=False).stdout.strip() == "active"
    webui = docker("inspect", "-f", "{{.State.Running}}", "sewshi-open-webui", check=False).stdout.strip() == "true"
    taken = []
    for address in listeners():
        port = int(address.rsplit(":", 1)[1])
        ours = webui if port == WEBUI_PORT else router  # model ports die with the unit (ExecStopPost)
        if port in SEWSHI_PORTS and not ours:
            taken.append(address)
    return ("FAIL", f"ports in use by something else: {taken}") if taken else ("PASS", "sewshi ports free or ours")


def check_stray_vllm():
    stray = []
    for pid in run(["pgrep", "-f", "vllm serve|vllm.entrypoints"], check=False).stdout.split():
        try:
            if "docker" not in Path(f"/proc/{pid}/cgroup").read_text():
                stray.append(pid)
        except FileNotFoundError:
            pass
    return ("FAIL", f"native vLLM running (pids {stray}); stop spark-vllm first") if stray else ("PASS", "no native vLLM")


def check_weights(registry):
    """Every pinned file must be in the cache and resolve to the blob the Hub lists for that revision."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
    api, missing, wrong, unverified = HfApi(), [], [], []
    for m in registry.served.values():
        for repo, revision in filter(None, [(m.repo, m.revision), m.drafter]):
            snapshot = HF_CACHE / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
            try:
                info = api.model_info(repo, revision=revision, files_metadata=True, timeout=30)
            except GatedRepoError as error:  # a subclass of RepositoryNotFoundError
                unverified.append(f"{repo} ({type(error).__name__})")
                continue
            except (RepositoryNotFoundError, RevisionNotFoundError) as error:
                wrong.append(f"{repo}@{revision[:8]} ({type(error).__name__})")
                continue
            except Exception as error:  # offline, rate-limited or gated: report, keep checking
                unverified.append(f"{repo} ({type(error).__name__})")
                continue
            for f in info.siblings:
                if any(fnmatch.fnmatch(f.rfilename, p) for p in m.exclude):  # as snapshot_download does
                    continue
                path = snapshot / f.rfilename
                if not path.exists():
                    missing.append(f"{m.alias}:{repo.split('/')[1]}/{f.rfilename}")
                # snapshot file -> models--*/blobs/<LFS sha256 or git blob id> (-> the shared hub/blobs store)
                elif Path(os.readlink(path)).name != (f.lfs.sha256 if f.lfs else f.blob_id):
                    wrong.append(f"{repo}/{f.rfilename}")
    if wrong:
        return "FAIL", f"cached weights differ from the pinned revision: {wrong}"
    if missing or unverified:
        shown = ", ".join((missing + unverified)[:4]) + (" ..." if len(missing + unverified) > 4 else "")
        return "WARN", f"{len(missing)} pinned files not downloaded, {len(unverified)} repos unverified ({shown})"
    return "PASS", "cached weights match every pinned revision"


def check_tailnet():
    if not tailscale_status().get("CertDomains"):
        return "WARN", "tailnet HTTPS is off: enable HTTPS Certificates in the admin console (DNS page)"
    return "PASS", "tailnet HTTPS certificates enabled"


def check_memory():
    available = meminfo()["MemAvailable"]
    return ("PASS" if available >= 10 else "FAIL"), f"MemAvailable {available:.1f} GiB (need >= 10)"


def check_secrets():
    if not ENV_FILE.exists():
        return "FAIL", f"{ENV_FILE} missing; run `sewshi init`"
    mode = ENV_FILE.stat().st_mode & 0o777
    return ("PASS", "secrets file present, mode 600") if mode == 0o600 else ("FAIL", f"{ENV_FILE} has mode {mode:o}")


def check_llama_swap(registry):
    path = registry.llama_swap_bin
    if not path.exists():
        return "WARN", "llama-swap not installed; run `sewshi download`"
    version = run([str(path), "-version"]).stdout.split()[1]
    expected = "v" + registry.llama_swap["version"]
    return ("PASS" if version == expected else "FAIL"), f"llama-swap {version} (pinned {expected})"


def check_linger():
    linger = run(["loginctl", "show-user", username(), "-p", "Linger", "--value"], check=False).stdout.strip()
    return ("PASS", "lingering enabled") if linger == "yes" else ("WARN", "lingering off; `sewshi up` enables it")


def main(args=None):
    registry = load()
    checks = [
        ("groups", check_groups), ("docker", check_docker), ("images", lambda: check_images(registry)),
        ("llama-swap", lambda: check_llama_swap(registry)), ("secrets", check_secrets),
        ("ports", check_ports), ("vllm", check_stray_vllm), ("weights", lambda: check_weights(registry)),
        ("memory", check_memory), ("tailnet", check_tailnet), ("linger", check_linger),
    ]
    failed = False
    for name, check in checks:
        try:
            verdict, detail = check()
        except Exception as error:
            verdict, detail = "FAIL", f"{type(error).__name__}: {error}"
        failed |= verdict == "FAIL"
        print(f"{verdict:4}  {name:11} {detail}")
    if failed:
        raise SystemExit(1)
