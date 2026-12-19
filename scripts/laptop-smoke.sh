#!/bin/sh
# Copy the Chat URL from `sewshi info` or export SEWSHI_HOSTNAME (bare DNS name).
# Export SEWSHI_API_KEY only when required. Prints only PASS/FAIL lines.
#   sh laptop-smoke.sh https://spark.example.ts.net
set -u
usage() {
    echo 'Pass the HTTPS Chat URL from `sewshi info` or set SEWSHI_HOSTNAME.' >&2
    exit 2
}
[ "$#" -le 1 ] || usage
host=${1:-https://${SEWSHI_HOSTNAME:-}}
host=${host%/}
# Never send a key over HTTP, to a path, or to a non-tailnet host.
case "$host" in https://*.*.ts.net) ;; *) usage ;; esac
case "${host#https://}" in *[!a-zA-Z0-9.-]*|.*|*..*|-*|*.-*|*-.*) usage ;; esac
api="$host:8443/v1"
model=${SEWSHI_MODEL:-coder}
fails=0

check() {  # check <name> <expected> <actual>
    if [ "$2" = "$3" ]; then echo "PASS  $1"; else echo "FAIL  $1 (expected $2, got $3)"; fails=$((fails + 1)); fi
}
code() { curl -q -s -o /dev/null -w '%{http_code}' --max-time "${TIMEOUT:-30}" "$@"; }

# Send the header over stdin so the key never appears on curl's command line.
auth="Authorization: Bearer ${SEWSHI_API_KEY:-none}"
unset SEWSHI_API_KEY
authorized() { printf '%s\n' "$auth" | "$@" -H @-; }

check "models with key" 200 "$(authorized code "$api/models")"
check "dashboard with key" 200 "$(authorized code "$host:8443/ui/")"
if [ "$(code "$api/models")" = 401 ]; then  # the key is required: it must guard every control
    check "dashboard without key" 401 "$(code "$host:8443/ui/")"
    check "unload without key" 401 "$(code -X POST "$host:8443/api/models/unload")"
else
    echo "PASS  no key required (require_api_key: false)"
fi
check "open webui" 200 "$(code "$host/health")"

# Thinking off, so only the answer can contain the word; [DONE] proves the stream finished cleanly.
body='{"model":"'"$model"'","max_tokens":2048,"stream":true,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Reply with the single word: pong"}]}'
reply=$(authorized curl -q -sN --max-time "${TIMEOUT:-1500}" -H 'Content-Type: application/json' -d "$body" "$api/chat/completions")
# Join the content deltas first: a word can arrive split across events ("P" + "ong").
content=$(printf '%s\n' "$reply" | sed -n 's/.*[{,]"content":"\([^"]*\)".*/\1/p' | tr -d '\n')
if printf '%s' "$reply" | grep -q '^data: \[DONE\]' && printf '%s' "$content" | grep -qi pong; then
    echo "PASS  streaming chat ($model)"
else
    echo "FAIL  streaming chat ($model)"; fails=$((fails + 1))
fi

# Embeddings beside the chat model: a vector of numbers comes back (SEWSHI_EMBED= skips this).
embed=${SEWSHI_EMBED-embed}
if [ -n "$embed" ]; then
    reply=$(authorized curl -q -s --max-time "${TIMEOUT:-1500}" -H 'Content-Type: application/json' \
        -d '{"model":"'"$embed"'","input":["sewshi laptop smoke test"]}' "$api/embeddings")
    if printf '%s' "$reply" | grep -q '"embedding": *\[ *-\{0,1\}[0-9]'; then
        echo "PASS  embeddings ($embed)"
    else
        echo "FAIL  embeddings ($embed)"; fails=$((fails + 1))
    fi
fi

[ "$fails" = 0 ] && echo "ALL PASS" || { echo "$fails FAILED"; exit 1; }
