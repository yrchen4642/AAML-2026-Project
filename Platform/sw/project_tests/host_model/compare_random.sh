#!/usr/bin/env bash
# Run two host_model builds on the same random inputs and require identical
# logits (raw float bits). Cases are split across all cores.
#
# usage: compare_random.sh REF_BIN NEW_BIN [N=200] [SEED=1]
set -euo pipefail

ref=${1:?REF_BIN}
new=${2:?NEW_BIN}
n=${3:-200}
seed=${4:-1}
jobs=$(nproc)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

run_split() {  # bin tag
  local per=$(( (n + jobs - 1) / jobs )) first=0 pids=()
  while (( first < n )); do
    local cnt=$(( n - first < per ? n - first : per ))
    "$1" --random "$cnt" --first "$first" --seed "$seed" > "$tmp/$2.$first" 2>/dev/null &
    pids+=($!)
    first=$(( first + cnt ))
  done
  for p in "${pids[@]}"; do wait "$p" || echo "a $2 job failed" >&2; done
  sort -n -k2 "$tmp/$2".* > "$tmp/$2.txt"
}

run_split "$ref" ref
run_split "$new" new

if [[ $(wc -l < "$tmp/ref.txt") -ne $n ]]; then
  echo "reference build did not finish all $n cases"; exit 2
fi
if diff -q "$tmp/ref.txt" "$tmp/new.txt" > /dev/null; then
  echo "random: $n cases (seed $seed) identical"
else
  echo "random: logits differ (ref < > new):"
  diff "$tmp/ref.txt" "$tmp/new.txt" | head -20
  exit 1
fi
