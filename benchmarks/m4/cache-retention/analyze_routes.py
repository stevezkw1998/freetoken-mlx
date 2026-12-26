"""Offline audit of frozen synthetic routes only; no MLX or hardware required."""
import itertools
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

def replay(groups, quota, mode):
    keep = set()
    last, counts = {}, Counter()
    hits = 0
    for i, group in enumerate(groups):
        group = set(group)
        hits += len(keep & group)
        for e in group:
            last[e] = i
            counts[e] += 1
        available = keep | group
        if mode == "recent":
            key = lambda e: (-last[e], -counts[e], e)
        elif mode == "frequency":
            key = lambda e: (-counts[e], -last[e], e)
        else:
            raise ValueError(mode)
        keep = set(sorted(available, key=key)[:quota])
    return hits

def exact_optimum(groups, quota):
    """Best offline retention, no prefetch: after each group select from old U requested."""
    states = {frozenset(): 0}
    for group in groups:
        requested = frozenset(group)
        next_states = {}
        for retained, score in states.items():
            score += len(retained & requested)
            pool = sorted(retained | requested)
            # Keeping a free slot cannot hurt when equal-size handles have no retention cost.
            for keep in itertools.combinations(pool, min(quota, len(pool))):
                state = frozenset(keep)
                next_states[state] = max(next_states.get(state, -1), score)
        states = next_states
    return max(states.values())

def brute(groups, q, retained=frozenset()):
    if not groups:
        return 0
    requested = frozenset(groups[0])
    pool = sorted(retained | requested)
    return len(retained & requested) + max(
        brute(groups[1:], q, frozenset(keep))
        for k in range(min(q, len(pool))+1)
        for keep in itertools.combinations(pool,k)
    )

def audit():
    # Compare with a brute force recursion that also allows leaving slots empty.
    groups = list(itertools.combinations(range(3), 2))
    tests = 0
    for seq in itertools.product(groups, repeat=4):
        for q in (0,1,2):
            assert exact_optimum(seq,q)==brute(seq,q)
            assert replay(seq,q,'recent')<=exact_optimum(seq,q)
            tests += 1
    routes = json.loads((ROOT/'receipts/synthetic-routes.json').read_text())
    measured = json.loads((ROOT/'receipts/metal-summary.json').read_text())
    out = []
    for case, seq in routes.items():
        layers = list(zip(*seq))
        assert len(layers)==24 and len(seq)==16
        assert all(len(g)==len(set(g))==4 for row in seq for g in row)
        row = next(r for r in measured['rows'] if r['case']==case)
        requests = 1536
        recent = sum(replay(s,2,'recent') for s in layers)
        freq = sum(replay(s,2,'frequency') for s in layers)
        optimum = sum(exact_optimum(s,2) for s in layers)
        assert recent == requests-row['diagnostic_loads'][1]
        assert 0<=recent<=optimum and 0<=freq<=optimum
        out.append(dict(case=case,requests=requests,global_measured_hits=requests-row['diagnostic_loads'][0],recent_hits=recent,frequency_hits=freq,optimal_hits=optimum,recent_pct=100*recent/requests,frequency_pct=100*freq/requests,optimal_pct=100*optimum/requests,scope='offline frozen synthetic component IDs; only recency and global were timed on Metal'))
    return dict(exact_brute_force_tests=tests,results=out)

if __name__ == '__main__':
    print(json.dumps(audit(),indent=2))
