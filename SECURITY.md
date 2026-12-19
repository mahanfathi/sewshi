# Access and privacy

sewshi is designed for one person on a trusted Spark. Treat every local user
and every device allowed to reach the server as an administrator.

## Before starting

1. Limit access to the Spark in your [tailnet policy](https://tailscale.com/docs/features/tailscale-serve).
   Review existing routes with `tailscale serve status`. The service manages
   ports 80, 443 and 8443 and reapplies the configuration at boot.
2. Review your DNS name before enabling [HTTPS certificates](https://tailscale.com/docs/how-to/set-up-https-certificates).
   The fully qualified device name appears in public Certificate Transparency logs.
3. Review [config/models.yaml](config/models.yaml) and the access table below.
   Do not use Funnel, a public reverse proxy or a public port forward.

| Entry point | Default access | What it exposes |
| --- | --- | --- |
| HTTPS 443 | No WebUI login | Shared chats, uploaded files, knowledge bases and admin settings |
| HTTPS 8443 | No API key | Inference, model controls, logs and request captures in the dashboard |
| HTTP 80 | No login | Redirects to the chat and dashboard |
| Host loopback | Local processes | WebUI on 3000, router on 9292 and individual vLLM backends starting at 18000 |

Set `require_api_key: true` in the registry and run `uv run sewshi up` to
protect llama-swap's API and dashboard. This leaves WebUI login disabled.
A device with WebUI access can still use the models. Keep the tailnet
restrictions in place.

## Secrets and data

- `sewshi init` and `sewshi init --dev` automatically enable the
  [Gitleaks hooks](docs/README.md#gitleaks-hooks) in each clone. Pre-commit
  scans staged additions, pre-push scans outgoing commits and CI checks the
  full history. Review changes yourself and remove secrets from every affected
  commit before pushing.
- `uv run sewshi init` creates `~/.config/sewshi/sewshi.env` with mode `0600`.
  Transfer only the API key to authorized clients using a secure channel.
  Keep the WebUI signing secret on the server.
- Client configs reference `SEWSHI_API_KEY`. Check the destination before
  using `--base-url`, `SEWSHI_HOSTNAME` or sending any authenticated request.
- Keep credentials, generated configs, chats, shell history and log dumps out
  of Git. Avoid sharing unfiltered Docker environment or Compose output.
  `sewshi info` can reveal your username, private addresses and device name.
- Model containers mount the Hugging Face Hub store read-only and load weights
  offline. Review image and model revisions before deploying, particularly
  recipes with `trust_remote_code`. Docker access is a privileged capability.
- The terminal agent can modify files and run commands. Review approvals.
  `--auto` grants broad permissions to the model. Use a disposable workspace
  for testing and keep sensitive files outside its reach.

## If a key is exposed

Rotate it promptly with `uv run sewshi init --rotate-key`, apply the change
with `uv run sewshi up` and update authorized clients. This rotates only the
sewshi API key. Revoke any exposed third-party token with its issuer.
See [backup and recovery](docs/operations.md#stop-back-up-and-restore) for
the data and settings to preserve before maintenance.

## Reporting problems

Use [private vulnerability reporting](https://github.com/mahanfathi/sewshi/security/advisories/new)
for security issues. Include the revision, affected component and a minimal
reproduction with synthetic data. Keep credentials and personal information
out of reports, screenshots and public issues.
