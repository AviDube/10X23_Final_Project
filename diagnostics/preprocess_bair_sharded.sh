#!/usr/bin/env bash
# Run the UNMODIFIED datasets/preprocess_bair.py in parallel shards (single-process
# run takes ~2.4 h; ~51 s per 256-trajectory tfrecord).
#
# Usage (from iVideoGPT/, with the TF venv active):
#   bash diagnostics/preprocess_bair_sharded.sh <softmotion30_44k dir> <save_path> [n_shards]
#
# Each shard gets an input dir of symlinks: a slice of train/*.tfrecords plus the
# test tfrecord (the script requires both splits). Output names come from the
# trajectory index, so train outputs never collide. Shard 0's test output is kept;
# other shards' test outputs are discarded.
set -euo pipefail
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); N=${3:-16}
WORK="$OUT/_shards"
mkdir -p "$OUT/train" "$OUT/test" "$WORK"
mapfile -t TRAIN < <(ls "$IN"/train/*.tfrecords | sort)
echo "${#TRAIN[@]} train tfrecords -> $N shards"
for ((k = 0; k < N; k++)); do
  mkdir -p "$WORK/in_$k/train" "$WORK/in_$k/test"
  ln -sf "$IN"/test/*.tfrecords "$WORK/in_$k/test/"
  for ((i = k; i < ${#TRAIN[@]}; i += N)); do ln -sf "${TRAIN[$i]}" "$WORK/in_$k/train/"; done
  python datasets/preprocess_bair.py --input_path "$WORK/in_$k" --save_path "$WORK/out_$k" \
    > "$WORK/log_$k.txt" 2>&1 &
  PIDS[$k]=$!
done
for ((k = 0; k < N; k++)); do
  wait "${PIDS[$k]}" || { echo "shard $k failed, see $WORK/log_$k.txt"; exit 1; }
done
for ((k = 0; k < N; k++)); do mv "$WORK/out_$k"/train/*.npz "$OUT/train/"; done
mv "$WORK/out_0"/test/*.npz "$OUT/test/"
echo "train: $(ls "$OUT/train" | wc -l) npz, test: $(ls "$OUT/test" | wc -l) npz"
rm -rf "$WORK"
