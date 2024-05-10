#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 is not installed."
    echo "Mac: install from https://www.python.org/downloads/ or 'brew install python'"
    echo "Linux: 'sudo apt install python3 python3-pip' or your distro's equivalent"
    exit 1
fi

echo "Checking required packages..."
if ! python3 -c "import numpy, numba, matplotlib" >/dev/null 2>&1; then
    echo "Installing required packages (one-time setup)..."
    python3 -m pip install --upgrade pip
    python3 -m pip install -r requirements.txt
fi

echo "Launching simulator..."
python3 nobust21_sim.py
