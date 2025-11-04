#!/usr/bin/env bash
# Run main.py and capture terminal errors into errors.txt
# Usage: bash run_main_capture_errors.sh

# Resolve script directory to run from project root even if invoked elsewhere
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
cd "$SCRIPT_DIR" || { echo "Failed to cd to script directory"; exit 1; }

# Clear previous error file
: > errors.txt

# Run and capture only stderr to errors.txt, and also mirror stderr to console
# If you want silent stderr in console, remove the tee part and use only redirection 2> errors.txt
python main.py 2> >(tee -a errors.txt >&2)

# Preserve exit code from python
exit $?