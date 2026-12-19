#!/bin/sh
# Install the same pinned Gitleaks for contributors and CI, outside the worktree.
set -eu

# A caller running inside another Git operation may have exported its own paths.
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR
CDPATH= cd "$(dirname "$0")/.."
if [ ! -e .git ]; then
    echo "Run the installer from a sewshi Git checkout." >&2
    exit 1
fi
for script in .githooks/pre-commit .githooks/pre-push .githooks/run-gitleaks; do
    if [ ! -f "$script" ] || [ ! -x "$script" ]; then
        echo "Cannot enable Gitleaks. Restore the executable $script and retry." >&2
        exit 1
    fi
done
common=$(git rev-parse --git-common-dir)
hooks=$(git config --get core.hooksPath || true)
if [ "$hooks" != .githooks ]; then
    if [ -n "$hooks" ]; then
        echo "Existing core.hooksPath detected. See docs/README.md for manual setup." >&2
        exit 1
    fi
    for hook in "$common"/hooks/*; do
        case "$hook" in *.sample) continue ;; esac
        if [ -f "$hook" ] && [ -x "$hook" ]; then
            echo "Existing Git hooks detected. See docs/README.md for manual setup." >&2
            exit 1
        fi
    done
fi

version=8.30.1
case "$(uname -sm)" in
    "Linux aarch64") asset=linux_arm64;  sha=e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080 ;;
    "Linux x86_64")  asset=linux_x64;    sha=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb ;;
    "Darwin arm64")  asset=darwin_arm64; sha=b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5 ;;
    "Darwin x86_64") asset=darwin_x64;   sha=dfe101a4db2255fc85120ac7f3d25e4342c3c20cf749f2c20a18081af1952709 ;;
    *) echo "Install Gitleaks on PATH and follow the manual setup in docs/README.md." >&2; exit 1 ;;
esac

tools="$common/tools"
mkdir -p "$tools"
if [ ! -x "$tools/gitleaks" ] || [ "$("$tools/gitleaks" version)" != "$version" ]; then
    tmp=$(mktemp -d "$tools/install.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    (
        cd "$tmp"
        url="https://github.com/gitleaks/gitleaks/releases/download/v$version"
        curl -q -fsSL --retry 3 -o gitleaks.tar.gz "$url/gitleaks_${version}_$asset.tar.gz"
        if command -v sha256sum >/dev/null 2>&1; then
            echo "$sha  gitleaks.tar.gz" | sha256sum --check
        else
            echo "$sha  gitleaks.tar.gz" | shasum -a 256 --check
        fi
        tar xzf gitleaks.tar.gz gitleaks
        test "$(./gitleaks version)" = "$version"
    )
    mv "$tmp/gitleaks" "$tools/gitleaks"
fi

if [ "$hooks" != .githooks ]; then
    git config --local core.hooksPath .githooks
fi
echo "Gitleaks $version enabled for staged changes and outgoing commits in this clone."
