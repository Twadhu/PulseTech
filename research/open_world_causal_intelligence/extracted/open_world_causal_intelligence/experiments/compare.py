"""compare.py new.json stored.json: are the verdicts of the common episodes the same?"""
import json
import sys

key = lambda r: (r["world"], r["seed"], r["family"], r["method"])
a, b = ({key(r): r for r in json.load(open(f))["rows"]} for f in sys.argv[1:3])
both = a.keys() & b.keys()
diff = [k for k in both if (a[k]["score"], a[k].get("known"), a[k].get("open"), a[k]["steps"]) != (b[k]["score"], b[k].get("known"), b[k].get("open"), b[k]["steps"])]
print(f"{len(both)} common episodes, {len(diff)} differ", diff[:5])
sys.exit(bool(diff) or not both)
