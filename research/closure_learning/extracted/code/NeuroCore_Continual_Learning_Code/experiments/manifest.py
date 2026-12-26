"""Write INTEGRATION_MANIFEST.json: every packaged file, its hash and its proposed destination."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = (("src/closure/frozen/", None), ("src/closure/", "src/machinepulse/closure/"), ("experiments/", "experiments/closure/"),
         ("configs/", "experiments/closure/configs/"), ("results/", "experiments/closure/results/"), ("tests/", "tests/"))


def destination(name):
    for prefix, target in RULES:
        if name.startswith(prefix):
            return target + name[len(prefix):] if target else "do not copy once the anchored study is integrated"
    return "standalone package only"


names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
files = {n: {"sha256": hashlib.sha256((ROOT / n).read_bytes()).hexdigest(), "destination": destination(n)}
         for n in names if n and n != "INTEGRATION_MANIFEST.json"}
(ROOT / "INTEGRATION_MANIFEST.json").write_text(json.dumps(
    {"target_repository": "Twadhu/PulseTech", "requires": ["neurocore.anchored", "machinepulse.anchored"],
     "status": "isolated; not integrated, not pushed", "files": files}, indent=1) + "\n")
