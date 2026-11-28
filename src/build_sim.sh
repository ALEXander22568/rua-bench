#!/bin/bash
# build_sim.sh BENCH [docker build args]: build rua-sim-BENCH from benches/BENCH (Dockerfile + its files) and sim/*.py
set -euo pipefail
B=$1; shift
H=$(cd "$(dirname "$0")" && pwd)
ctx=$(mktemp -d "$H/.build-$B-XXXX"); trap 'rm -rf "$ctx"' EXIT
cp -r "$H/benches/$B/." "$ctx/"
cp "$H"/sim/*.py "$ctx/"
docker build -t "rua-sim-$B" "$@" "$ctx"
