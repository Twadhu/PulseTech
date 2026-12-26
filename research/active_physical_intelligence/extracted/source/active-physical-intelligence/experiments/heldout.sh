#!/bin/sh
# All held-out runs, round 2, about 25 minutes on four cores. Each line is one part of about a minute.
set -e
cd "$(dirname "$0")/.."
mkdir -p results/full
part() { suite=$1; range=$2; name=$3; shift 3; python3 experiments/run.py --suite "$suite" --seeds "$range" --output "results/full/${name}_$(echo "$range" | tr ':' '_').json" "$@"; }
for r in 5001:5008 5009:5016 5017:5024 5025:5032 5033:5040; do part main $r main; done
for r in 5101:5106 5107:5112 5113:5118 5119:5124 5125:5130; do part notools $r notools; done
for r in 5201:5210 5211:5220 5221:5230; do part limited $r limited; done
for r in 5301:5320 5321:5340; do part regreased $r regreased; done
for r in 5401:5408 5409:5416 5417:5424 5425:5430; do part mismatch $r mismatch; done
part outside 5501:5530 outside
for r in 5001:5008 5009:5015; do part main $r white --white; part main $r certify --policies witness --set certify=1; done
python3 experiments/certificate.py --study bound --seeds 5601:5636 --output results/full/certificate_bound.json
python3 experiments/certificate.py --study predict --seeds 5701:5712 --output results/full/certificate_predict.json
python3 experiments/certificate.py --study advice --seeds 5801:5812 --output results/full/certificate_advice.json
python3 experiments/distinctions.py --seeds 5901:5912 --output results/full/distinctions.json
python3 experiments/compact.py --seeds 5951:5958 --output results/full/compact.json
