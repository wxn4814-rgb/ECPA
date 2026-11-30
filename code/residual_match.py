"""Label-free restoration of unmatched paragraphs after frozen R117 placement.

The original graph is kept. New edges may use only vertices with original
degree zero; this preserves every previously correct linked component.
Context comes from a monotone chain of unique verbatim 1:1 baseline anchors.
"""
from collections import Counter, defaultdict
import re
import unicodedata

import model
import retained

SHORT_TOKEN_LIMIT = 10


def literal(text):
    return unicodedata.normalize('NFC', text.strip())


def symbols(text):
    # Preserve case, numbers, punctuation, Greek letters, and mathematical signs.
    return re.findall(r'\w+|[^\w\s]', literal(text))


def contains(sequence, part):
    return bool(part) and any(sequence[i:i+len(part)] == part for i in range(len(sequence)-len(part)+1))


def context(case, baseline):
    n, m = len(case['old']), len(case['new'])
    degree_old = Counter(i for i,j in baseline)
    degree_new = Counter(j for i,j in baseline)
    texts = {s:[literal(p['text']) for p in case[s]] for s in ('old','new')}
    frequency = {s:Counter(texts[s]) for s in texts}
    anchors = sorted((i,j) for i,j in baseline if degree_old[i] == degree_new[j] == 1
                     and texts['old'][i] and texts['old'][i] == texts['new'][j]
                     and frequency['old'][texts['old'][i]] == frequency['new'][texts['new'][j]] == 1)
    # Deterministic longest increasing subsequence based only on paragraph order.
    chains = []
    for k,anchor in enumerate(anchors):
        choices = [chains[h] for h in range(k) if anchors[h][1] < anchor[1]]
        previous = min(choices,key=lambda c:(-len(c),c)) if choices else ()
        chains.append(previous+(anchor,))
    chain = min(chains,key=lambda c:(-len(c),c)) if chains else ()
    boundaries = [(-1,-1),*chain,(n,m)]
    intervals = []
    # Without a real anchor, a document-wide exact/short shortcut is not applied.
    if chain:
        for left,right in zip(boundaries,boundaries[1:]):
            intervals.append({'left_anchor':left,'right_anchor':right,
                'old':[i for i in range(left[0]+1,right[0]) if not degree_old[i]],
                'new':[j for j in range(left[1]+1,right[1]) if not degree_new[j]]})
    return {'anchors':list(chain),'intervals':intervals,'text':texts,
            'original_unmatched_old':sorted(set(range(n))-set(degree_old)),
            'original_unmatched_new':sorted(set(range(m))-set(degree_new))}


def restore(case, baseline, *, whole, short):
    baseline = set(baseline)
    ctx = context(case, baseline)
    additions = []
    for interval_number, interval in enumerate(ctx['intervals']):
        old = list(interval['old']); new = list(interval['new'])
        if not old or not new:
            continue
        accepted = []
        if whole:
            by_old,by_new=defaultdict(list),defaultdict(list)
            for i in old:by_old[ctx['text']['old'][i]].append(i)
            for j in new:by_new[ctx['text']['new'][j]].append(j)
            for text in sorted(by_old.keys() & by_new.keys()):
                if text and len(by_old[text]) == len(by_new[text]) == 1:
                    i,j=by_old[text][0],by_new[text][0]
                    accepted.append({'edge':(i,j),'mechanism':'anchored_whole_retention','literal_text':text})
        used_old={r['edge'][0] for r in accepted};used_new={r['edge'][1] for r in accepted}
        old=[i for i in old if i not in used_old];new=[j for j in new if j not in used_new]
        if short and old and new:
            lengths={s:{k:len(model.tokenize(case[s][k]['text'])) for k in ix} for s,ix in [('old',old),('new',new)]}
            literal_tokens={s:{k:symbols(case[s][k]['text']) for k in ix} for s,ix in [('old',old),('new',new)]}
            pairs=[]
            for i in old:
                for j in new:
                    a,b=lengths['old'][i],lengths['new'][j]
                    if not 2 <= min(a,b) <= SHORT_TOKEN_LIMIT:
                        continue
                    # Full shorter content must appear literally, retaining mathematical symbols.
                    if a <= b and contains(literal_tokens['new'][j],literal_tokens['old'][i]):pairs.append((i,j))
                    elif b <= a and contains(literal_tokens['old'][i],literal_tokens['new'][j]):pairs.append((i,j))
            if pairs:
                import math
                ev=retained.build_evidence(case,pairs)
                local_fee=math.log2((1+len(old))*(1+len(new)))
                by_edge=defaultdict(list)
                for item in ev['items']:
                    i,j=item['edge']
                    extent=item['old_span'][1]-item['old_span'][0]
                    if extent==min(lengths['old'][i],lengths['new'][j]):by_edge[i,j].append(item)
                eligible={e:max(items,key=lambda x:x['gain']) for e,items in by_edge.items()
                          if max(x['gain'] for x in items)>local_fee}
                old_degree=Counter(i for i,j in eligible);new_degree=Counter(j for i,j in eligible)
                # Accept only mutually unambiguous positive-gain edges. No fitted margin.
                for (i,j),item in sorted(eligible.items()):
                    if old_degree[i] == new_degree[j] == 1:
                        accepted.append({'edge':(i,j),'mechanism':'anchored_short_local_fee',
                            'gain':item['gain'],'local_fee':local_fee,'original_fee':ev['fee'],
                            'local_old_options':len(old),'local_new_options':len(new),
                            'shorter_tokens':min(lengths['old'][i],lengths['new'][j]),
                            'evidence_words':item['words'],'old_span':item['old_span'],'new_span':item['new_span']})
        for row in accepted:
            row.update(interval=interval_number,left_anchor=interval['left_anchor'],right_anchor=interval['right_anchor'])
        additions.extend(accepted)
    extra={tuple(r['edge']) for r in additions}
    assert len(extra)==len(additions)
    assert len({i for i,j in extra})==len({j for i,j in extra})==len(extra)
    assert {i for i,j in extra} <= set(ctx['original_unmatched_old'])
    assert {j for i,j in extra} <= set(ctx['original_unmatched_new'])
    return {'edges':sorted(baseline|extra),'additions':additions,'anchor_count':len(ctx['anchors']),
            'interval_count':len(ctx['intervals']),'existing_edges_preserved':True,'new_edges_use_only_original_degree_zero_nodes':True}
