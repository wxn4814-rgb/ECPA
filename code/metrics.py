from collections import Counter, defaultdict

def components(edges):
    adjacent, incident = defaultdict(set), defaultdict(set)
    for c, o, n in edges:
        a, b = (c,"old",o), (c,"new",n)
        adjacent[a].add(b); adjacent[b].add(a)
        incident[a].add((c,o,n)); incident[b].add((c,o,n))
    unseen, index, parts = set(adjacent), {}, []
    while unseen:
        todo, nodes, es = [min(unseen)], set(), set()
        while todo:
            n = todo.pop()
            if n in nodes: continue
            nodes.add(n); es.update(incident[n]); todo.extend(adjacent[n]-nodes)
        unseen -= nodes
        for n in nodes: index[n] = len(parts)
        parts.append((nodes, es))
    return index, parts

def union_parts(edges):
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for c,o,n in edges:
        a,b = root((c,"old",o)),root((c,"new",n)); parent[b] = a
    out = defaultdict(set)
    for e in edges: out[root((e[0],"old",e[1]))].add(e)
    return {frozenset(v) for v in out.values()}

def score(pred, gold, groups, components, union_parts):
    index, parts = components(pred)
    exact = {frozenset(es) for _, es in parts}
    assert exact == union_parts(pred)
    details = []
    for g in groups:
        required = set(map(tuple, g['edges']))
        nodes = {(g['case_id'], side, n) for side, key in [('old', 'old_ids'), ('new', 'new_ids')] for n in g[key]}
        closure = set().union(*(parts[i][1] for i in {index[n] for n in nodes if n in index}))
        missing, extra = required - pred, closure - gold
        correct = not missing and not extra
        assert correct == (frozenset(required) in exact)
        state = 'correct' if correct else 'both' if missing and extra else 'missing_only' if missing else 'extra_only'
        details.append({'group_id': g['group_id'], 'case_id': g['case_id'], 'kind': g['kind'], 'state': state,
                        'missing_edges': sorted(missing), 'extra_edges_in_prediction_closure': sorted(extra)})
    scores = {}
    kind_sets = {'one_to_one': {'one_to_one'}, 'unchanged': {'unchanged'},
                 'one_to_one_including_unchanged': {'one_to_one', 'unchanged'}, 'split': {'split'},
                 'merge': {'merge'}, 'regroup': {'regroup'}, 'complex': {'split', 'merge', 'regroup'},
                 'all_linked_groups': {'one_to_one', 'unchanged', 'split', 'merge', 'regroup'}}
    for key, kinds in kind_sets.items():
        rows = [d for d in details if d['kind'] in kinds]
        counts = Counter(d['state'] for d in rows)
        scores[key] = {'total': len(rows), 'correct': counts['correct'],
                       'complete_rate': counts['correct'] / len(rows) if rows else None,
                       **{k: counts[k] for k in ['missing_only', 'extra_only', 'both']}}
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    metrics = {'predicted_edges': len(pred), 'reference_edges': len(gold), 'tp': tp, 'fp_vs_reference': fp, 'fn': fn,
               'precision': tp / len(pred) if pred else 0.0, 'recall': tp / len(gold) if gold else 0.0, 'f1': 2 * tp / (len(pred) + len(gold)) if pred or gold else 0.0}
    return {'groups': scores, 'edge_metrics': metrics, 'failed_groups': [d for d in details if d['state'] != 'correct']}
