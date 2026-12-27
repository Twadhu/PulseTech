"""Supplementary deterministic theorem checks, not tuning the pilot."""
import random, json, math
from itertools import combinations
from pathlib import Path

def main():
    rng=random.Random(45812)
    nchecks=0
    for _ in range(1000):
        n=rng.randint(1,8); k=rng.randint(0,(n-1)//2)
        intervals=[tuple(sorted((rng.randint(-12,12),rng.randint(-12,12)))) for i in range(n)]
        q=[x for x in range(-12,13) if sum(a<=x<=b for a,b in intervals)>=n-k]
        if q:
            assert max(q)-min(q)<=sorted(b-a for a,b in intervals)[2*k]
        nchecks+=1
    for s in range(-20,21):
        for x in range(-30,31):
            assert abs(x-s)+abs(x)>=abs(s)
    # Exact candidate-set encoding lower bound: unique sets yield distinct answers.
    sets=list(combinations(range(8),3))
    assert len(set(sets))==math.comb(8,3)==56
    # Intersection may amplify approximation error.
    A={0,100}; B={1,100}; J={0,100}
    assert max(min(abs(x-y) for y in B) for x in A)==1
    assert max(min(abs(x-y) for y in B & J) for x in A & J)==100
    return dict(status='passed',quorum_width_cases=nchecks,triangle_bound_cases=41*61,
                exact_memory_distinct_sets=56,minimum_bits=6,intersection_amplification_example=True,
                scope='Post-pilot mathematical checks only; no benchmark changes or new measurements.')
if __name__=='__main__':
    print(json.dumps(main(),indent=2))
