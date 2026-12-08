#!/usr/bin/env bash
# Train (train.py) on each split's gallery and evaluate on its queries, one run after another.
# usage: bash logs/queue_ft.sh <prefix> [train.py options...]     e.g.  bash logs/queue_ft.sh mlhead --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 0 --save
#        SPLITS="all" bash logs/queue_ft.sh <prefix> --save ...      other splits than the default seven
# Runs are named <prefix>_<split>; python ft_summary.py <prefix> prints the table.
PY="${PY:-python}"  # e.g. PY=/path/to/venv/python bash logs/<this script>
cd "$(dirname "$0")/.." || exit 1
prefix=$1; shift
for split in ${SPLITS:-fold0 fold1 fold2 fold3 fold4 no_cloudy no_sunny}; do
  name="${prefix}_$split"
  echo "=== start $name $(date +%H:%M:%S)"
  PYTHONUTF8=1 "$PY" -u train.py --split "$split" --name "$name" "$@" > "logs/ft_$name.log" 2>&1
  echo "=== done $name exit $? $(date +%H:%M:%S): $(grep -E '^(final|classifier)' "logs/ft_$name.log" | tr '\n' ';')"
done
