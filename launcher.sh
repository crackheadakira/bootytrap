#!/bin/sh
# Starts the Bootytrap launcher (the GTK GUI), building it first when it is missing or out of date.
# Arguments go to the launcher.
set -eu
repo=$(cd "$(dirname "$0")" && pwd)
manifest="$repo/launcher/Cargo.toml"
bin="$repo/launcher/target/release/bootytrap-launcher"

if ! command -v cargo >/dev/null 2>&1; then
    echo "launcher.sh: cargo is not installed (https://rustup.rs)" >&2
    exit 1
fi
# cargo checks what changed: a second or so when nothing did
if [ ! -x "$bin" ]; then
    echo "launcher.sh: building the launcher (first run: a few minutes)..." >&2
fi
if ! log=$(cargo build --release --quiet --manifest-path "$manifest" -p launcher-gtk 2>&1); then
    printf '%s\n' "$log" >&2
    echo "launcher.sh: the launcher did not build" >&2
    exit 1
fi
exec "$bin" "$@"
