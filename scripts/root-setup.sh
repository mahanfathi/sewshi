#!/usr/bin/env bash
# Root-only guardrails for sewshi. Run it yourself over SSH: sudo is needed once.
#   - earlyoom: kill a runaway vLLM before GB10 freezes (it can hard-freeze instead of OOM-killing)
#   - vm.swappiness=10: keep model weights out of swap
# Idempotent; safe to re-run.
set -euo pipefail

sudo -v

if ! dpkg -s earlyoom >/dev/null 2>&1; then
    sudo apt-get install -y earlyoom
fi

# earlyoom matches --prefer/--avoid against /proc/PID/comm. vLLM workers show up as
# "VLLM::EngineCore" or "vllm"; never match "python", which would also hit Open WebUI.
want='EARLYOOM_ARGS="-m 5 -s 100 -r 3600 --prefer ^(vllm|VLLM|llama-server) --avoid ^(sshd|tailscaled|dockerd|containerd|systemd|llama-swap)$"'
if ! grep -qxF "$want" /etc/default/earlyoom 2>/dev/null; then
    echo "$want" | sudo tee /etc/default/earlyoom >/dev/null
fi
sudo systemctl enable earlyoom >/dev/null 2>&1
sudo systemctl restart earlyoom

conf=/etc/sysctl.d/90-sewshi.conf
if [ "$(cat "$conf" 2>/dev/null)" != "vm.swappiness = 10" ]; then
    echo "vm.swappiness = 10" | sudo tee "$conf" >/dev/null
    sudo sysctl -q -p "$conf"
fi

echo "earlyoom: $(systemctl is-active earlyoom); swappiness: $(cat /proc/sys/vm/swappiness)"
