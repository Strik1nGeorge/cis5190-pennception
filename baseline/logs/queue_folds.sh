#!/usr/bin/env bash
# Regression baseline: location folds 1-4, one after another, same recipe as fold 0 (the `aug` run).
PY="${PY:-python}"  # e.g. PY=/path/to/venv/python bash logs/<this script>
cd "$(dirname "$0")/.." || exit 1
for k in 1 2 3 4; do
  echo "=== start aug_f$k $(date +%H:%M:%S)"
  PYTHONUTF8=1 "$PY" -u train_local.py --name aug_f$k --aug --epochs 15 --lr 3e-4 --cosine --fold $k > logs/aug_f$k.log 2>&1
  echo "=== done aug_f$k exit $? $(date +%H:%M:%S): $(tail -1 logs/aug_f$k.log)"
done
