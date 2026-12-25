#!/bin/zsh
# Clear Air on the default local relay, GPU required.  Pass --source FILE to review a recording.
cd "${0:A:h}" || exit 1
exec .venv/bin/python _ClearAir.py --device mps --require-mps "$@"
