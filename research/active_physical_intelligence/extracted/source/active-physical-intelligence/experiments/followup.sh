#!/bin/sh
# Follow-ups after round 2: the corrected speed screen, and a dry run of the falsification experiment.
set -e
cd "$(dirname "$0")/.."
mkdir -p results/follow
P="witness,greedy information,heuristic,cheapest,D-optimal"
run() { python3 experiments/run.py --encoder-margin 0.1 --workers 2 "$@"; }
run --seeds 5001:5040 --scenarios "encoder scale" --policies "$P" --output results/follow/margin_encoder_main.json &
run --seeds 5301:5340 --scenarios "encoder scale" --policies "$P" --suite regreased --output results/follow/margin_encoder_regreased.json &
wait
run --seeds 5001:5008 --policies "witness,greedy information" --output results/follow/margin_all_1.json &
run --seeds 5009:5016 --policies "witness,greedy information" --output results/follow/margin_all_2.json &
wait
python3 experiments/falsifier.py --seeds 6001:6040 --output results/follow/falsifier.json
python3 experiments/followup.py
