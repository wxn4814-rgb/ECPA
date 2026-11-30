"""Token-capacitated phrase evidence and explicit competing edit partitions.

No learned classifier, LLM, official-reference access, contiguity restriction, or
fixed maximum edit-group cardinality. Large components use bounded proposals.
"""
from collections import Counter, defaultdict
import math
import re
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from common import ROOT

STOP = frozenset((ROOT / 'stopwords.txt').read_text(encoding='utf-8').split())


def tokenize(text):
    text = re.sub(r'\[CITE:.*?\]\s*\]', ' ', text)
    return [m.group().lower() for m in re.finditer(r'[A-Za-z0-9]+', text)]


def original_evidence(feat, candidate_edges):
    counts, _, weights, _, _, _, _ = feat
    totals = [sum(sum(c.values()) for c in side) for side in counts]
    fee = math.log2(2 * (1 + totals[0]) * (1 + totals[1]))
    capacities = {(side, p, atom): count for side, cs in enumerate(counts)
                  for p, c in enumerate(cs) for atom, count in c.items()}
    items = []
    for i, j in candidate_edges:
        for atom in sorted(counts[0][i].keys() & counts[1][j].keys()):
            items.append({'edge': (i, j), 'gain': weights[atom] - 1e-8 * abs(i / len(counts[0]) - j / len(counts[1])),
                          'upper': min(counts[0][i][atom], counts[1][j][atom]), 'integer': 0,
                          'resources': [(0, i, atom), (1, j, atom)], 'atom': atom})
    return {'items': items, 'capacities': capacities, 'fee': fee, 'representation': 'original_bigrams'}


def maximal_runs(a, b):
    index = defaultdict(list)
    for j, word in enumerate(b):
        index[word].append(j)
    for i, word in enumerate(a):
        for j in index[word]:
            if i and j and a[i - 1] == b[j - 1]:
                continue
            length = 1
            while i + length < len(a) and j + length < len(b) and a[i + length] == b[j + length]:
                length += 1
            if length >= 2:
                yield i, j, length


def phrase_evidence(case, candidate_edges):
    tokens = [[tokenize(p['text']) for p in case[s]] for s in ['old', 'new']]
    paragraphs = tokens[0] + tokens[1]
    freq = Counter(w for p in paragraphs for w in p if w not in STOP)
    df = Counter(w for p in paragraphs for w in set(p) if w not in STOP)
    total = sum(freq.values())
    pcount = len(paragraphs)
    # Word rarity and paragraph dispersion are computed from this input pair only.
    # Shared words necessarily occur in >=2 paragraphs; denominator normalizes that best case.
    weights = {w: math.log2(1 + total / f) * math.log2(1 + pcount / df[w]) /
               math.log2(1 + pcount / 2) for w, f in freq.items()}
    capacities = {(s, p, t): 1 for s, ps in enumerate(tokens) for p, words in enumerate(ps) for t in range(len(words))}
    items = []
    for i, j in candidate_edges:
        a, b = tokens[0][i], tokens[1][j]
        location_bits = math.log2((1 + len(a)) * (1 + len(b)))
        for u, v, length in maximal_runs(a, b):
            gain = sum(weights.get(w, 0) for w in a[u:u + length]) - location_bits
            if gain <= 0:
                continue
            items.append({'edge': (i, j), 'gain': gain, 'upper': 1, 'integer': 1,
                          'resources': [(0, i, k) for k in range(u, u + length)] + [(1, j, k) for k in range(v, v + length)],
                          'old_span': [u, u + length], 'new_span': [v, v + length],
                          'words': a[u:u + length], 'location_bits': location_bits})
    return {'items': items, 'capacities': capacities,
            'fee': math.log2((1 + len(case['old'])) * (1 + len(case['new']))),
            'representation': 'maximal_exact_token_spans', 'token_counts': [[len(p) for p in side] for side in tokens]}


def group_cost(size):
    # Explicit non-additive description charge. This is a testable design choice,
    # not a derived universal optimum or an externally calibrated probability.
    return max(0, size - 2) * math.log2(max(2, size))


def group_proposals(n, m, edges, edge_potential):
    adj = {v: set() for v in range(n + m)}
    for i, j in edges:
        adj[i].add(n + j)
        adj[n + j].add(i)
    unseen = set(adj)
    result, modes = set(), []
    while unseen:
        seed = min(unseen)
        component, stack = {seed}, [seed]
        while stack:
            v = stack.pop()
            for w in adj[v] - component:
                component.add(w)
                stack.append(w)
        unseen -= component
        if len(component) == 1:
            continue
        modes.append({'vertices': len(component), 'mode': 'exhaustive' if len(component) <= 16 else 'bounded_proposals'})
        frontier = {frozenset([v]) for v in component}
        for size in range(2, len(component) + 1):
            next_level = {g | {v} for g in frontier for u in g for v in adj[u] - g}
            if len(component) > 16 and len(next_level) > 256:
                def ranking(g):
                    benefit = sum(edge_potential[i, j] for i, j in edges if i in g and n + j in g)
                    return -(benefit - group_cost(len(g))), tuple(sorted(g))
                next_level = set(sorted(next_level, key=ranking)[:256])
            result.update(next_level)
            frontier = next_level
        result.add(frozenset(component))
        # Preserve all direct pairs and full stars even when beam proposals are used.
        result.update(frozenset([v]) | adj[v] for v in component if adj[v])
        result.update(frozenset([i, n + j]) for i, j in edges if i in component)
    result.update(frozenset([v]) for v in range(n + m))
    return sorted(result, key=lambda g: (len(g), tuple(sorted(g)))), modes


def solve(case, evidence, use_groups):
    started = time.monotonic()
    n, m = len(case['old']), len(case['new'])
    potential = defaultdict(float)
    for item in evidence['items']:
        potential[item['edge']] += item['gain'] * item['upper']
    # This is an upper bound; an edge unable to pay its own activation is dominated.
    edges = sorted(e for e, gain in potential.items() if gain > evidence['fee'])
    edge_set = set(edges)
    items = [v for v in evidence['items'] if v['edge'] in edge_set]
    costs, integrality, bounds = [], [], []
    row, col, data, lower, upper = [], [], [], [], []
    def variable(cost, integer, bound):
        k = len(costs)
        costs.append(cost); integrality.append(integer); bounds.append(bound)
        return k
    def constraint(coefficients, lo, hi):
        r = len(upper)
        lower.append(lo); upper.append(hi)
        for k, value in coefficients:
            row.append(r); col.append(k); data.append(value)
    edge_vars = {e: variable(evidence['fee'], 1, 1) for e in edges}
    item_vars = [variable(-item['gain'], item['integer'], item['upper']) for item in items]
    resources, gates = defaultdict(list), defaultdict(list)
    for k, item in zip(item_vars, items):
        gates[item['edge']].append((k, 1))
        for resource in item['resources']:
            resources[resource].append((k, 1))
    for resource, coefficients in resources.items():
        constraint(coefficients, 0, evidence['capacities'][resource])
    for e, coefficients in gates.items():
        capacity = sum(items[k - len(edges)]['upper'] for k, _ in coefficients)
        constraint(coefficients + [(edge_vars[e], -capacity)], -np.inf, 0)
    groups, group_vars, modes = [], [], []
    if use_groups:
        groups, modes = group_proposals(n, m, edges, potential)
        group_vars = [variable(group_cost(len(g)), 1, 1) for g in groups]
        for v in range(n + m):
            constraint([(k, 1) for k, g in zip(group_vars, groups) if v in g], 1, 1)
        for (i, j), k in edge_vars.items():
            constraint([(k, 1)] + [(q, -1) for q, g in zip(group_vars, groups) if i in g and n + j in g], -np.inf, 0)
    if not costs:
        return {'edges': [], 'status': 'ok', 'solver_status': 0, 'mip_gap': 0,
                'score': 0, 'seconds': time.monotonic() - started, 'traces': [], 'groups': [], 'group_modes': modes}
    matrix = coo_matrix((data, (row, col)), shape=(len(upper), len(costs))).tocsc()
    result = milp(c=np.array(costs), integrality=np.array(integrality), bounds=Bounds(0, bounds),
                  constraints=LinearConstraint(matrix, lower, upper), options={'time_limit': 45, 'mip_rel_gap': 0})
    if result.status != 0 or result.x is None:
        raise RuntimeError(f'No certified optimum: {result.status}: {result.message}')
    x = result.x
    assert np.max(matrix @ x - upper) < 1e-6
    assert np.max(np.array(lower) - matrix @ x) < 1e-6
    assert min(x) > -1e-6 and np.max(x - bounds) < 1e-6
    assert all(abs(x[k] - round(x[k])) < 1e-6 for k, integral in enumerate(integrality) if integral)
    chosen = sorted(e for e, k in edge_vars.items() if x[k] > .5)
    traces = []
    for k, item in zip(item_vars, items):
        if x[k] > 1e-6:
            assert item['edge'] in chosen
            traces.append({a: b for a, b in item.items() if a != 'resources'} | {'amount': float(x[k])})
    selected_groups = [sorted(g) for g, k in zip(groups, group_vars) if x[k] > .5]
    if use_groups:
        for g in selected_groups:
            reached = {g[0]}
            while True:
                nxt = reached | {n + j for i, j in chosen if i in reached} | {i for i, j in chosen if n + j in reached}
                if nxt == reached:
                    break
                reached = nxt
            assert reached == set(g), 'Disconnected group should be dominated by its component partition'
    return {'edges': chosen, 'status': 'ok', 'solver_status': int(result.status),
            'mip_gap': float(result.mip_gap or 0), 'score': -float(result.fun),
            'seconds': time.monotonic() - started, 'fee': evidence['fee'], 'traces': traces,
            'groups': selected_groups, 'group_modes': modes, 'group_proposals': len(groups),
            'variables': len(costs), 'evidence_items': len(items),
            'group_charge': sum(group_cost(len(g)) for g in selected_groups)}
