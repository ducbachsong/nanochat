#!/bin/bash
# report_qkv.sh — the unlimited qkv search so far, ranked by the ratio to the default timed around each setting
cd ~/nanochat
LOG=search_qkv_ratio.log
CSV=cuda/tuners/qkv/search_16384_1536.csv
echo "=== qkv search by ratio, 16384 x 1536, $(date -u +%H:%M:%S) UTC: $(grep -c '^round' $LOG) rounds, $(($(wc -l < $CSV) - 1)) of 1464 settings timed$(grep -q SEARCH_DONE $LOG && echo ', DONE')"
grep '^the default (the' $LOG | sed 's/the default (the kernel file.s setting), /default: /'
echo "progress (every 10th round and the new bests):"
grep '^round' $LOG | awk '{ if ($0 ~ /new$/ || $2 % 10 == 0) print "  " $0 }' | tail -12
echo "the 10 best by ratio (time over the default's timed around it; below 1 is faster):"
printf "  %-7s %-8s %-8s %-4s %-5s %-7s %-5s %-5s %-4s %-6s %-5s %-6s\n" ratio xdefault ms rg cols stages clust regs infl promo rows blocks
tail -n +2 $CSV | sort -t, -k31 -g | head -10 | awk -F, '{ b = ($23 == 0 ? "fit" : ($23 == 2 ? "x2" : ($23 == -1 ? "1/sq" : $23)));
    printf "  %-7.4f %-8.3f %-8.4f %-4s %-5s %-7s %-5s %-5s %-4s %-6s %-5s %-6s\n", $31, 1 / $31, $29, $12, $13, $14, $15, $16, $17, $19, $22, b }'
[ -s clocks_ratio.log ] && echo "SM clock (MHz: samples): $(cut -d' ' -f1 clocks_ratio.log | sort | uniq -c | sort -rn | head -4 | awk '{printf "%s: %s  ", $2, $1}')"
grep -q SEARCH_DONE $LOG && { echo "final:"; sed -n '/^the check/,/^SEARCH_DONE/p' $LOG | grep -v '^    \$\|settings$\|SEARCH_DONE'; }
true
