"""show.py file... : table per method and family, and every confident error of the proposed method."""
import json, sys
from collections import Counter, defaultdict
R=[r for f in sys.argv[1:] for r in json.load(open(f))["rows"]]
BAD=("wrong","missed","false alarm","partial")
for m in dict.fromkeys(r["method"] for r in R):
    S=[r for r in R if r["method"]==m]; print(f"{m:22s}",len(S),{k:round(v/len(S),3) for k,v in Counter(r["score"] for r in S).most_common()})
for r in R:
    if r["method"] in ("falsify","long") and r["score"] in BAD: print(r["method"],r["seed"],r["world"],r["family"],r["score"],r["kind"],r["known"],r["open"],r["law"],round(r["p"],2),"excluded",r["excluded_truth"],r["steps"])
x=[r["excluded_truth"] for r in R if r["method"]=="falsify" and (r["excluded_truth"] is not None)]; print("true class excluded",sum(x),len(x))
