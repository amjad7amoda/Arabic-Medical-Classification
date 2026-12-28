#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONHOME PYTHONPATH
for python in .venv/bin/python python3.12 python3.11 python3; do
    if "$python" -I bootstrap.py --probe >/dev/null 2>&1; then
        exec "$python" -I bootstrap.py "$@"
    fi
done
echo "Install 64-bit Python 3.12 or 3.11 with venv and pip, then try again." >&2
exit 1
