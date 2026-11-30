#!/bin/bash
# report_qkv.sh — the unlimited qkv search so far: the default, the rounds' progress, the 10 fastest timed, the clock
cd ~/nanochat
LOG=search_qkv_unlimited.log
CSV=cuda/tuners/qkv/search_16384_1536.csv
echo "=== qkv search, 16384 x 1536, $(date -u +%H:%M:%S) UTC: $(grep -c '^round' $LOG) rounds, $(($(wc -l < $CSV) - 1)) of 1464 settings timed$(grep -q SEARCH_DONE $LOG && echo ', DONE')"
grep '^the default (the' $LOG | sed 's/the default (the kernel file.s setting), /default: /'
echo "progress (every 10th round and the new bests):"
grep '^round' $LOG | awk '{ if ($0 ~ /new$/ || $2 % 10 == 0) print "  " $0 }' | sed 's/ (\([0-9.]*% of the roofline\))//' | tail -12
echo "the 10 fastest timed:"
printf "  %-9s %-8s %-4s %-6s %-7s %-5s %-6s %-4s %-6s %-6s %-6s\n" ms xdefault rg cols stages clust regs infl promo rows blocks
DEFAULT=$(grep '^the default (the' $LOG | sed 's/.*their median: \([0-9.]*\) ms.*/\1/')
tail -n +2 $CSV | sort -t, -k29 -g | head -10 | awk -F, -v d="$DEFAULT" '{ b = ($23 == 0 ? "fit" : ($23 == 2 ? "x2" : ($23 == -1 ? "1/sq" : $23)));
    printf "  %-9.4f %-8.3f %-4s %-6s %-7s %-5s %-6s %-4s %-6s %-6s %-6s\n", $29, d / $29, $12, $13, $14, $15, $16, $17, $19, $22, b }'
[ -s clocks_unlimited.log ] && echo "SM clock (MHz: samples): $(cut -d' ' -f1 clocks_unlimited.log | sort | uniq -c | sort -rn | head -4 | awk '{printf "%s: %s  ", $2, $1}')"
grep -q SEARCH_DONE $LOG && { echo "final:"; sed -n '/^the default [0-9]/,/PROMOTION_STEPS/p' $LOG; }
