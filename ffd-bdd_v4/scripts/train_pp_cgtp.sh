#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" train_s2.py -c configs/arcface_distance_for_sub.yaml "$@"
