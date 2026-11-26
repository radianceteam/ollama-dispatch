#!/bin/sh
# Install the latest ollama-dispatch release on Linux (amd64 or arm64).
#
#   curl -fsSL https://raw.githubusercontent.com/radianceteam/ollama-dispatch/main/install.sh | sh
#
# Environment: VERSION (default: latest), PREFIX (default: /usr/local/bin).
set -eu

REPO="radianceteam/ollama-dispatch"
VERSION="${VERSION:-latest}"
PREFIX="${PREFIX:-/usr/local/bin}"

say() { printf '%s\n' "$*" >&2; }
fail() { say "error: $*"; exit 1; }

[ "$(uname -s)" = "Linux" ] || fail "release binaries are for Linux. On other systems use Docker (ghcr.io/$REPO) or 'cargo install --git https://github.com/$REPO'."

case "$(uname -m)" in
    x86_64 | amd64) arch=amd64 ;;
    aarch64 | arm64) arch=arm64 ;;
    *) fail "unsupported CPU: $(uname -m) (amd64 and arm64 are built)" ;;
esac

if [ "$VERSION" = "latest" ]; then
    base="https://github.com/$REPO/releases/latest/download"
else
    base="https://github.com/$REPO/releases/download/$VERSION"
fi
file="ollama-dispatch-linux-$arch"

if command -v curl >/dev/null 2>&1; then
    get() { curl -fsSL "$1" -o "$2"; }
elif command -v wget >/dev/null 2>&1; then
    get() { wget -qO "$2" "$1"; }
else
    fail "need curl or wget"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

say "Downloading $file ($VERSION)..."
get "$base/$file" "$tmp/$file" || fail "download failed: $base/$file"
get "$base/$file.sha256" "$tmp/$file.sha256" || fail "download failed: $base/$file.sha256"

(cd "$tmp" && sha256sum -c "$file.sha256" >/dev/null 2>&1) || fail "checksum mismatch, not installing"
chmod 755 "$tmp/$file"

if [ ! -d "$PREFIX" ]; then
    mkdir -p "$PREFIX" 2>/dev/null || { command -v sudo >/dev/null 2>&1 && sudo mkdir -p "$PREFIX"; } || fail "cannot create $PREFIX"
fi
if [ -w "$PREFIX" ]; then
    mv "$tmp/$file" "$PREFIX/ollama-dispatch"
elif command -v sudo >/dev/null 2>&1; then
    sudo mv "$tmp/$file" "$PREFIX/ollama-dispatch"
else
    fail "$PREFIX is not writable; set PREFIX=\$HOME/.local/bin"
fi

say "Installed $PREFIX/ollama-dispatch"
say "Next: ollama-dispatch new-key my-app   (then see https://github.com/$REPO#quick-start)"
