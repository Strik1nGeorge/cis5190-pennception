#!/usr/bin/env bash
# Regression baseline: the three whole-session holdouts, one after another, same recipe as fold 0.
PY="${PY:-python}"  # e.g. PY=/path/to/venv/python bash logs/<this script>
cd "$(dirname "$0")/.." || exit 1
for s in cloudy sunny 1121; do
  echo "=== start aug_no_$s $(date +%H:%M:%S)"
  PYTHONUTF8=1 "$PY" -u train_local.py --name aug_no_$s --aug --epochs 15 --lr 3e-4 --cosine --holdout $s > logs/aug_no_$s.log 2>&1
  echo "=== done aug_no_$s exit $? $(date +%H:%M:%S): $(tail -1 logs/aug_no_$s.log)"
done
