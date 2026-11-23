#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
    echo "Usage: $0 <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> <threads>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/kestrelbin"

if [ ! -x "$BIN" ]; then
    "$SCRIPT_DIR/build.sh"
fi

exec "$BIN" "$1" "$2" "$3" "$4" "$5"
