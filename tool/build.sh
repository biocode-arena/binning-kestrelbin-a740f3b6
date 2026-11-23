#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rm -f "$SCRIPT_DIR/kestrelbin"
g++ -O3 -std=c++17 -fopenmp -DNDEBUG \
    -Wall -Wextra -Wno-unused-parameter \
    "$SCRIPT_DIR/src/main.cpp" \
    -o "$SCRIPT_DIR/kestrelbin"
