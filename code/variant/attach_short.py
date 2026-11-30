"""Attach adjacent short fragments using disjoint residual content, without labels.

Original R117 edges are immutable. Previous free-node supplements compete with
the new proposals; only an overtaken supplement can be replaced.
"""
from collections import Counter, defaultdict
import normalized_short as ns

PARAMETERS={
    'short_token_min':2,'short_token_limit':10,
    'source_coverage_min':0.80,'residual_coverage_min':0.60,
    'existing_target_coverage_min':0.60,'combined_target_coverage_min':0.80,
    'best_margin_min':0.10,'matched_tokens_min':2,
    'source_neighbor_distance':1,'two_real_long_anchors':True,
    'matching':'ordered_lcs_on_unexplained_slot',
    'original_edges_immutable':True,'compete_with_previous_free_candidates':True,
    'uncovered_target_positions_capacity':1,'single_pass':True,
}

def alignment(a,b):
    """Deterministic maximum ordered matches, including target positions."""
    n,m=len(a),len(b)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            dp[i][j]=1+dp[i+1][j+1] if a[i]==b[j] else max(dp[i+1][j],dp[i][j+1])
    pairs=[];i=j=0
    while i<n and j<m:
        if a[i]==b[j]:pairs.append((i,j));i+=1;j+=1
        elif dp[i+1][j]>=dp[i][j+1]:i+=1
        else:j+=1
    return pairs

def residual_description(desc,tokens):
    return {'tokens':tokens,'math_mode':desc['math_mode'],
        'negations':Counter(t for t in tokens if t in ns.NEGATIONS),
        'equation_references':['reference']*tokens.count(ns.REF_TOKEN)}

def restore(case,base,free_recovery):
    import model,residual_match
    base=set(map(tuple,base))
    lengths={s:[len(model.tokenize(b['text'])) for b in case[s]] for s in ['old','new']}
    desc={s:[ns.describe(b['text'],model.STOP) for b in case[s]] for s in ['old','new']}
    links={'old':defaultdict(set),'new':defaultdict(set)}
    for i,j in base:links['old'][i].add(j);links['new'][j].add(i)
    ctx=residual_match.context(case,base)
    anchors=[(i,j) for i,j in ctx['anchors'] if min(lengths['old'][i],lengths['new'][j])>10]
    free_scores=defaultdict(list)
    for row in free_recovery['considered_pairs']:
        for side,index in zip(['old','new'],row['edge']):free_scores[side,index].append(row['score'])
    coverage_cache={};considered=[];eligible=[];rejections=Counter()
    def target_coverage(side,target):
        key=side,target
        if key in coverage_cache:return coverage_cache[key]
        other='new' if side=='old' else 'old'
        source=sorted(links[other][target]);tokens=[];owners=[]
        for index in source:
            part=desc[side][index]['tokens'];tokens.extend(part);owners.extend([index]*len(part))
        target_tokens=desc[other][target]['tokens']
        matched=alignment(tokens,target_tokens);by_source=defaultdict(list)
        for p,q in matched:by_source[owners[p]].append(q)
        covered={q for _,q in matched}
        result=(source,by_source,covered,target_tokens)
        coverage_cache[key]=result
        return result
    for interval,(left,right) in enumerate(zip(anchors,anchors[1:])):
        for side,axis in [('old',0),('new',1)]:
            other='new' if side=='old' else 'old'
            for source in range(left[axis]+1,right[axis]):
                if links[side][source] or not 2<=lengths[side][source]<=10:continue
                targets=set()
                for near in [source-1,source+1]:targets.update(links[side].get(near,set()))
                for target in sorted(targets):
                    if not left[1-axis]<target<right[1-axis]:continue
                    partners,by_source,covered,tokens=target_coverage(side,target)
                    edge=[source,target] if side=='old' else [target,source]
                    row={'edge':edge,'source_side':side,'source_index':source,'target_index':target,
                        'interval':interval,'left_anchor':list(left),'right_anchor':list(right),
                        'existing_source_partners':partners,'covered_target_positions':sorted(covered),
                        'target_effective_tokens':tokens,'source_effective_tokens':desc[side][source]['tokens']}
                    def reject(reason):row['decision']=reason;rejections[reason]+=1;considered.append(row)
                    if not tokens:reject('empty_target');continue
                    before=len(covered)/len(tokens);row['existing_target_coverage']=before
                    if before+1e-12<PARAMETERS['existing_target_coverage_min']:reject('weak_existing_relation');continue
                    prev=[k for k in partners if k<source];following=[k for k in partners if k>source]
                    if any(not by_source[k] for k in partners):reject('unexplained_existing_partner');continue
                    lo=max((p for k in prev for p in by_source[k]),default=-1)+1
                    hi=min((p for k in following for p in by_source[k]),default=len(tokens))
                    # The insertion slot lies between the existing neighboring sources.
                    positions=[p for p in range(lo,hi) if p not in covered]
                    slot=[tokens[p] for p in positions]
                    row.update(residual_target_positions=positions,residual_effective_tokens=slot)
                    sim,reason=ns.similarity(desc[side][source],residual_description(desc[other][target],slot))
                    if reason:reject(reason);continue
                    witness=alignment(desc[side][source]['tokens'],slot);matched=len(witness)
                    src_cov=matched/len(desc[side][source]['tokens']);res_cov=matched/len(slot)
                    used=[positions[q] for _,q in witness];after=(len(covered)+matched)/len(tokens)
                    score=2*matched/(len(desc[side][source]['tokens'])+len(slot))
                    row.update(score=score,matched_effective_tokens=matched,source_coverage=src_cov,
                        residual_coverage=res_cov,combined_target_coverage=after,
                        matched_target_positions=used,matched_source_positions=[p for p,q in witness])
                    if matched<PARAMETERS['matched_tokens_min']:reject('too_little_effective_content');continue
                    if src_cov+1e-12<PARAMETERS['source_coverage_min'] or res_cov+1e-12<PARAMETERS['residual_coverage_min']:
                        reject('residual_coverage_below_threshold');continue
                    if after+1e-12<PARAMETERS['combined_target_coverage_min']:reject('combined_coverage_below_threshold');continue
                    row['decision']='eligible';considered.append(row);eligible.append(row)
    additions=[]
    for row in eligible:
        side,source,target=row['source_side'],row['source_index'],row['target_index']
        alternatives=list(free_scores[side,source]);target_options=[]
        for other in eligible:
            if other is row:continue
            if other['source_side']==side and other['source_index']==source:alternatives.append(other['score'])
            if (other['source_side']==side and other['target_index']==target and
                set(other['matched_target_positions'])&set(row['matched_target_positions'])):target_options.append(other['score'])
        margin_source=row['score']-max(alternatives,default=0)
        margin_target=row['score']-max(target_options,default=0)
        row.update(source_best_margin=margin_source,target_position_best_margin=margin_target)
        if min(margin_source,margin_target)+1e-12<PARAMETERS['best_margin_min']:
            row['decision']='not_unambiguous_best';rejections[row['decision']]+=1;continue
        row['decision']='accepted';additions.append(row)
    occupied={(r['source_side'],r['source_index']) for r in additions}
    assert len(occupied)==len(additions)
    resources=Counter((r['source_side'],r['target_index'],p) for r in additions for p in r['matched_target_positions'])
    assert max(resources.values(),default=0)<=1
    removed=[];retained=[]
    for row in free_recovery['additions']:
        i,j=row['edge']
        (removed if ('old',i) in occupied or ('new',j) in occupied else retained).append(row)
    edges=base|{tuple(r['edge']) for r in retained}|{tuple(r['edge']) for r in additions}
    assert base<=edges
    return {'edges':sorted(edges),'additions':additions,'replaced_free_additions':removed,
        'retained_free_additions':retained,'considered_pairs':considered,'rejection_counts':dict(rejections),
        'original_edges_preserved':True,'new_residual_positions_disjoint':True,
        'coverage_basis':'deterministic token LCS of existing linked paragraphs; not optimizer witness positions'}
