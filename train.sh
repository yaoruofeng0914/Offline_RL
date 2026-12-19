#!/bin/bash
# Preview by default. Resolve the launcher relative to this script, not the caller.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 1
exec python -B "$root/train_benchmark.py" "$@"
