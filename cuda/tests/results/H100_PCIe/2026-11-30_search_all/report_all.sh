#!/bin/bash
# report_all.sh — the 15 unlimited searches so far: one row a product (timed / all, the best ratio, the check's verdict)
cd ~/nanochat
OUT=$(ls -d cuda/tests/results/*/*_search 2>/dev/null | tail -1)
echo "=== 15 searches by ratio, 16384 x 1536, $(date -u +%H:%M:%S) UTC$(grep -q ALL_DONE ~/search_all.log && echo ', ALL DONE')"
printf "%-29s %-8s %-11s %-6s %-9s %-8s %s\n" product state timed rounds default best verdict
for p in qkv attention_output mlp_up mlp_down head qkv_input_grad attention_output_input_grad mlp_up_input_grad \
         mlp_down_input_grad head_input_grad qkv_weight_grad attention_output_weight_grad mlp_up_weight_grad \
         mlp_down_weight_grad head_weight_grad; do
    L=$OUT/search_$p.txt
    if [ ! -s "$L" ]; then printf "%-29s %s\n" $p waiting; continue; fi
    total=$(grep -m1 -o ': [0-9]* settings; round 0' $L | grep -o '[0-9]*' | head -1)
    last=$(grep '^round' $L | tail -1)
    timed=$(echo "$last" | sed -n 's/^round [0-9]*: \([0-9]*\) timed.*/\1/p')
    rounds=$(grep -c '^round' $L)
    default=$(grep -m1 -o 'their median: [0-9.]*' $L | grep -o '[0-9.]*$')
    best=$(echo "$last" | grep -o 'the best [0-9.]*x' | grep -o '[0-9.]*x')
    if grep -q 'the default stays' $L; then state=done; verdict="default stays"
    elif grep -q 'the winner' $L; then state=done; verdict=$(grep -o 'the winner [0-9.]*x its speed, about [0-9.]* ms' $L)
    elif pgrep -f "train_$p search" > /dev/null; then state=running; verdict=$( [ -n "$(grep -c 'the check' $L | grep -v '^0$')" ] && echo checking)
    else state=stopped; verdict="$(tail -1 $L | cut -c1-60)"; fi
    printf "%-29s %-8s %-11s %-6s %-9s %-8s %s\n" $p $state "${timed:-0}/${total:-?}" $rounds "${default:-?}" "${best:--}" "$verdict"
done
grep -q FAILED ~/search_all.log && grep FAILED ~/search_all.log
[ -s ~/clocks_all.log ] && echo "SM clock in the last 5 min (MHz: samples): $(tail -60 ~/clocks_all.log | cut -d, -f1 | sort | uniq -c | sort -rn | head -3 | awk '{printf "%s: %s  ", $2, $1}')"
true
