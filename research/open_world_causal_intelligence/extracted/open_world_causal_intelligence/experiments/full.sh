#!/bin/sh
# All final runs. About two hours on 4 cores. Every file is independent.
cd "$(dirname "$0")/.."
M="falsify,information,long,closed,old greedy,old witness,fixed"
for a in 7001 7005 7009 7013 7017; do
  python3 experiments/run.py --seeds $a:$((a+3)) --world a --methods "$M" --output results/full/a_$a.json
done
for a in 7101 7106; do
  python3 experiments/run.py --seeds $a:$((a+4)) --world b --methods "falsify,closed,old greedy" --output results/full/b_$a.json
done
python3 experiments/run.py --seeds 7001:7008 --world a --methods "posterior,nometer" --output results/full/ablation.json
echo finished
