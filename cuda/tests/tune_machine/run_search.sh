#!/bin/bash
# run_search.sh — the best setting of each 8-bit product at each shape of a ladder, the smallest first, with as few
# settings timed as the model can manage: builds the tuner (cuda/tuner/train_tuner.cu), check_clock and each kernel's
# collector, then one search over every kernel in PRODUCTS (the 8 trained today: not head, head_input_grad or the
# weight_grads). One model for them all, the target kernel a token of it, carried from shape to shape: at each shape
# each kernel in turn, round 0 the kernel file's setting with random ones until the model is trained, then with the
# model's best; then the model, trained on everything timed (its loss printed each round), picks the next settings to
# time; until 3 rounds find nothing faster. Each setting is timed once, labelled by its share of the H100's FP8 peak.
# The model in cuda/tuner/model.bin, each kernel's timings in cuda/tuner/<product>/ (search_<tokens>_<width>.csv a
# shape), each shape's #defines and the ladder's summary printed at the end, the log in
# cuda/tests/results/<GPU>/<date>_search/. Then cuda/tests/test_vs_cublas_8bit.cu sets the kernel files against cuBLAS.
#
#     bash cuda/tests/tune_machine/run_search.sh                        # the tuner's TUNER_DEFAULT_SHAPES: 512x512 to 32768x4096
#     SHAPES="4096x1024 8192x1536 16384x1536" PRODUCTS="qkv mlp_up" bash cuda/tests/tune_machine/run_search.sh
#     TOKENS=16384 WIDTH=1536 bash cuda/tests/tune_machine/run_search.sh   # one shape
#     SEARCH_OPTIONS="--unlimited" bash cuda/tests/tune_machine/run_search.sh   # each kernel at each shape until every setting is timed
#     CLOCK=off bash cuda/tests/tune_machine/run_search.sh              # no check_clock: the SM clock not checked
#
# The clock (CLOCK=auto, the default): check_clock runs first. If the SM clock holds by itself under load, or can be
# locked (NVML: run as root) at a clock that holds, the search drops any line timed off that clock (--clock-mhz), the
# lock let go at the end; else the clock is not checked (the times move with it under the power limit).
set -u
cd "$(dirname "$0")/../../.."
PRODUCTS=${PRODUCTS:-"qkv attention_output mlp_up mlp_down qkv_input_grad attention_output_input_grad mlp_up_input_grad mlp_down_input_grad"}
SHAPES=${SHAPES:-}                                        # <tokens>x<width> ..., any order: the search runs them the smallest first
TOKENS=${TOKENS:-}                                        # with WIDTH: one shape, in SHAPES' place
WIDTH=${WIDTH:-}
SEARCH_OPTIONS=${SEARCH_OPTIONS:-}                        # passed to the search: --unlimited, --patience 5, ...
CLOCK=${CLOCK:-auto}                                      # auto (check_clock decides), off, or a clock in MHz held by other means
BUILD_JOBS=${BUILD_JOBS:-8}
NVCC_FLAGS="-O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a"
export PATH=/usr/local/cuda/bin:$PATH
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /_/g')
OUT=cuda/tests/results/$GPU/$(date +%Y-%m-%d)_search
mkdir -p "$OUT" bin
SHAPE_OPTIONS=""                                          # none: the tuner's own ladder
if [ -n "$SHAPES" ]; then SHAPE_OPTIONS="--shapes $(echo $SHAPES | tr ' ' ',')"
elif [ -n "$TOKENS" ] || [ -n "$WIDTH" ]; then SHAPE_OPTIONS="--tokens ${TOKENS:-16384} --width ${WIDTH:-1536}"
fi
# 1. the builds: the tuner, check_clock and each kernel's collector, BUILD_JOBS at once
SOURCES="cuda/tuner/train_tuner.cu cuda/tests/tune_machine/check_clock.cu"
for product in $PRODUCTS; do SOURCES="$SOURCES cuda/tests/tune_machine/collect_${product}_8bit.cu"; done
for source in $SOURCES; do
    while [ "$(jobs -rp | wc -l)" -ge "$BUILD_JOBS" ]; do sleep 2; done
    name=$(basename "$source" .cu)
    ( nvcc $NVCC_FLAGS "$source" -o bin/$name > "$OUT/build_$name.log" 2>&1 && echo "built $name" \
        || echo "FAILED to build $name (see $OUT/build_$name.log)" ) &
done
wait
# 2. the clock: held (by itself, or locked; then let go at the end) and checked, or not
CLOCK_OPTIONS=""
case "$CLOCK" in
    auto)
        if [ -x bin/check_clock ]; then
            ./bin/check_clock --keep > "$OUT/check_clock.txt" 2>&1
            cat "$OUT/check_clock.txt"
            clock_mode=$(sed -n 's/^clock_mode=\([a-z]*\) .*//p' "$OUT/check_clock.txt" | tail -1)
            clock_mhz=$(sed -n 's/^clock_mode=[a-z]* clock_mhz=\([0-9]*\)$//p' "$OUT/check_clock.txt" | tail -1)
            [ "$clock_mode" = locked ] && trap './bin/check_clock --reset' EXIT
            if [ "$clock_mode" = locked ] || [ "$clock_mode" = fixed ]; then CLOCK_OPTIONS="--clock-mhz $clock_mhz"; fi
        else echo "no check_clock: the clock not checked"; fi ;;
    off) ;;
    *[!0-9]*|"") echo "CLOCK is auto, off or a clock in MHz"; exit 1 ;;
    *) CLOCK_OPTIONS="--clock-mhz $CLOCK" ;;
esac
echo "the search's clock: ${CLOCK_OPTIONS:-not checked}"
# 3. one search over the kernels whose collectors built: the ladder's summary printed
KERNELS=""
for product in $PRODUCTS; do
    if [ -x bin/collect_${product}_8bit ]; then KERNELS="${KERNELS:+$KERNELS,}$product"; else echo "skipped $product: not built"; fi
done
[ -x bin/train_tuner ] && [ -n "$KERNELS" ] || { echo "nothing to search: the tuner or every collector failed to build"; exit 1; }
./bin/train_tuner search --kernels "$KERNELS" $SHAPE_OPTIONS $CLOCK_OPTIONS $SEARCH_OPTIONS > "$OUT/search.txt" 2>&1 \
    && sed -n '/^the ladder, /,$p' "$OUT/search.txt" || echo "FAILED (see $OUT/search.txt)"
echo "ALL_DONE: $OUT"
