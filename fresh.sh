#!/bin/bash
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d "$PWD/repeat_XXXXXXXX")
cp -r inputs opendock run.py analyze.py submit.sh "$dir/"
cd "$dir"
mkdir logs results
touch .fresh
echo "Fresh run directory $dir"
sbatch submit.sh
