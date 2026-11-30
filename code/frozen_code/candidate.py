"""Exact candidate feature/cache functions extracted from the actual R117 pipeline."""
from collections import Counter, defaultdict
from pathlib import Path
import heapq
import math
import re
STOP = set((Path(__file__).resolve().parent / 'candidate_stopwords.txt').read_text('utf-8').split()) | {'math', 'cite'}
def features(case):
    counts, positions = [], []
    for side in ['old', 'new']:
        cs, ps = [], []
        for block in case[side]:
            text = re.sub(r'\[CITE:.*?\]\s*\]', ' ', block['text'])
            toks = [m.group().lower() for m in re.finditer(r'[A-Za-z0-9]+', text)
                    if m.group().lower() not in STOP]
            atoms = list(zip(toks[:-1], toks[1:]))
            cs.append(Counter(atoms))
            p = defaultdict(list)
            for k, atom in enumerate(atoms):
                p[atom].append(k)
            ps.append(p)
        counts.append(cs)
        positions.append(ps)
    freq = sum(counts[0] + counts[1], Counter())
    total = sum(freq.values())
    weights = {w: math.log2(1 + total / f) for w, f in freq.items()}
    masses = [[sum(weights[w] * v for w, v in c.items()) for c in side] for side in counts]
    overlap, whole, static = {}, {}, {}
    for i, a in enumerate(counts[0]):
        for j, b in enumerate(counts[1]):
            g = sum(min(a[w], b[w]) * weights[w] for w in a.keys() & b.keys())
            overlap[i, j] = g
            whole[i, j] = 2 * g / max(1e-12, masses[0][i] + masses[1][j])
            static[i, j] = g / max(1e-12, masses[0][i]) + g / max(1e-12, masses[1][j])
    return counts, positions, weights, masses, overlap, whole, static

def residual_candidates(feat, budget):
    counts, _, weights, masses, _, whole, _ = feat
    covered = [[Counter() for _ in side] for side in counts]
    shared = {(i, j): list(counts[0][i].keys() & counts[1][j].keys()) for i, j in whole}
    versions = {e: 0 for e in whole}
    remaining = set(whole)

    def entry(e):
        i, j = e
        a, b = counts[0][i], counts[1][j]
        gain = 0.0
        for w in shared[e]:
            matched = min(a[w], b[w])
            gain += weights[w] * max(0, matched - covered[0][i][w]) / max(1e-12, masses[0][i])
            gain += weights[w] * max(0, matched - covered[1][j][w]) / max(1e-12, masses[1][j])
        return -gain, -whole[e], e, versions[e]

    heap = [entry(e) for e in whole]
    heapq.heapify(heap)
    selected = []
    while len(selected) < budget:
        _, _, e, version = heapq.heappop(heap)
        if e not in remaining or version != versions[e]:
            continue
        selected.append(e)
        remaining.remove(e)
        i, j = e
        for w in shared[e]:
            c = min(counts[0][i][w], counts[1][j][w])
            covered[0][i][w] = max(covered[0][i][w], c)
            covered[1][j][w] = max(covered[1][j][w], c)
        # Only these gains can change; all other heap entries remain exact.
        affected = {(i, y) for y in range(len(counts[1]))} | {(x, j) for x in range(len(counts[0]))}
        for other in affected & remaining:
            versions[other] += 1
            heapq.heappush(heap, entry(other))
        if len(heap) > 4 * max(1, len(remaining)):
            heap = [entry(e) for e in remaining]
            heapq.heapify(heap)
    return sorted(selected)

def generate(case):
    n,m=len(case['old']),len(case['new'])
    return residual_candidates(features(case),min(n*m,2*max(n,m)))
