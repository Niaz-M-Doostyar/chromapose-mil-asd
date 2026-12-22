#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
    echo 'Usage: bash run_developmental.sh /absolute/path/to/prepared-project' >&2
    exit 2
fi
ROOT="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$(command -v "${PYTHON:-python3}")"
RUN="$(mktemp -d "$ROOT/order-study.XXXXXXXX")"
cd "$RUN"
mkdir private
echo "Private run directory $RUN"
for prog in geometry encoders moment order stats pathcheck quality; do
    echo "Running $prog"
    "$PY" "$HERE/developmental/$prog.py" "$ROOT" > "$prog.log"
done
# Export only the study-level summaries in a new folder for the plotting workflow.
mkdir clinical
cp checks.json synthetic.json estimates.csv decisions.csv permutation_validation.csv shifts.csv contrasts.csv within_fold.csv clinical/
"$PY" -c 'import sys; sys.path.insert(0,sys.argv[1]); import verify; verify.developmental()' "$HERE"
echo 'Keep the run private. The clinical subfolder holds aggregate files only.'
