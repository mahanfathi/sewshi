#!/bin/sh
# Publish sewshi on the tailnet with `tailscale serve` (HTTPS, tailnet only, never Funnel).
#   :443  -> Open WebUI (no login: the tailnet is the boundary)
#   :8443 -> llama-swap: the API under /v1 and its dashboard under /ui (optional API key)
#   :80   -> a page that sends plain-http visitors (e.g. a URL typed without https://) to :443
# Idempotent; tailscaled keeps the config across reboots. The sewshi-serve user unit runs this
# at boot and on every `sewshi up`. Usage: scripts/serve.sh [--off]
set -eu

if [ "${1:-}" = "--off" ]; then
    tailscale serve --https=8443 off 2>/dev/null || true
    tailscale serve --https=443 off 2>/dev/null || true
    tailscale serve --http=80 off 2>/dev/null || true
    tailscale serve status
    exit 0
fi

# Without HTTPS certificates the first serve call would start an interactive enable flow,
# and repeated certificate requests can lock the name out of Let's Encrypt for ~34 h.
domains=$(tailscale status --json | jq -r '.CertDomains // [] | length')
if [ "$domains" = "0" ]; then
    cat >&2 <<'EOF'
Tailnet HTTPS is off. Enable it once, then re-run this script:
  1. Open https://login.tailscale.com/admin/dns
  2. Under "HTTPS Certificates", click "Enable HTTPS".
     (This publishes the machine name in Certificate Transparency logs.)
EOF
    exit 1
fi

# Serve only the redirect directory. An existing install may reboot before its
# first `sewshi up` with generated pages. Keep the old pages until that render.
redirect="$HOME/.config/sewshi/generated/redirect"
if [ ! -e "$redirect/index.html" ] && [ ! -e "$redirect/ui/index.html" ]; then
    repo=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
    redirect="$repo/deploy/redirect"
fi
if [ ! -f "$redirect/index.html" ] || [ ! -f "$redirect/ui/index.html" ]; then
    echo 'Missing HTTP redirect pages. Run `sewshi up` to generate them.' >&2
    exit 1
fi

tailscale serve --bg --yes --https=8443 http://127.0.0.1:9292
tailscale serve --bg --yes --https=443 http://127.0.0.1:3000
tailscale serve --bg --yes --http=80 "$redirect"
tailscale serve status
