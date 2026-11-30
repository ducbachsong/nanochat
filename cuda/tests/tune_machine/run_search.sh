#!/bin/bash
# run_search.sh — the best setting of each 8-bit product for one shape: builds each kernel's collector and tuner program,
# then each tuner's search (round 0 the kernel file's setting and random ones; then the model, trained on what is timed
# at this shape, picks the next settings to time; until 3 rounds find nothing faster). Each kernel's files in
# cuda/tuners/<product>/ (search_<tokens>_<width>.csv, model.bin), its #defines printed at the end, the log in
# cuda/tests/results/<GPU>/<date>_search/.
#
#     bash cuda/tests/tune_machine/run_search.sh                        # 16,384 tokens, width 1,536 (d24's micro-batch of 8)
#     TOKENS=32768 WIDTH=2048 PRODUCTS="qkv mlp_up" bash cuda/tests/tune_machine/run_search.sh
#     SEARCH_OPTIONS="--unlimited" bash cuda/tests/tune_machine/run_search.sh   # each search until every setting is timed
set -u
cd "$(dirname "$0")/../../.."
PRODUCTS=${PRODUCTS:-"qkv attention_output mlp_up mlp_down head qkv_input_grad attention_output_input_grad mlp_up_input_grad mlp_down_input_grad head_input_grad qkv_weight_grad attention_output_weight_grad mlp_up_weight_grad mlp_down_weight_grad head_weight_grad"}
TOKENS=${TOKENS:-16384}
WIDTH=${WIDTH:-1536}
SEARCH_OPTIONS=${SEARCH_OPTIONS:-}                        # passed to each search: --unlimited, --patience 5, ...
BUILD_JOBS=${BUILD_JOBS:-8}
NVCC_FLAGS="-O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a"
export PATH=/usr/local/cuda/bin:$PATH
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
OUT=cuda/tests/results/$GPU/$(date +%Y-%m-%d)_search
mkdir -p "$OUT" bin
# 1. the builds: each kernel's tuner program and collector, BUILD_JOBS at once
for product in $PRODUCTS; do
    for source in cuda/tuners/${product}/train_${product}.cu cuda/tests/tune_machine/collect_${product}_8bit.cu; do
        while [ "$(jobs -rp | wc -l)" -ge "$BUILD_JOBS" ]; do sleep 2; done
        name=$(basename "$source" .cu)
        ( nvcc $NVCC_FLAGS "$source" -o bin/$name > "$OUT/build_$name.log" 2>&1 && echo "built $name" \
            || echo "FAILED to build $name (see $OUT/build_$name.log)" ) &
    done
done
wait
# 2. each kernel's search, one after another (they share the GPU)
for product in $PRODUCTS; do
    [ -x bin/train_${product} ] && [ -x bin/collect_${product}_8bit ] || { echo "skipped $product: not built"; continue; }
    ./bin/train_${product} search --tokens "$TOKENS" --width "$WIDTH" $SEARCH_OPTIONS > "$OUT/search_${product}.txt" 2>&1 \
        && tail -16 "$OUT/search_${product}.txt" || echo "FAILED $product (see $OUT/search_${product}.txt)"
done
echo "ALL_DONE: $OUT"
