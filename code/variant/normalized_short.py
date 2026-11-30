"""Conservative short-paragraph recovery on unused nodes of a frozen alignment.

Only text, order, and existing predictions are used. Reference labels, document
identifiers and reference-specific exceptions are never consulted.
"""
from collections import Counter,defaultdict
import re,unicodedata

PARAMETERS={
    'short_token_min':2,'short_token_limit':10,
    'shorter_effective_coverage_min':0.80,
    'longer_effective_coverage_min':0.60,
    'mutual_best_margin_min':0.10,
    'matched_effective_tokens_min':2,
    'equation_reference_only_exception':True,
    'require_two_real_long_anchors':True,
    'long_anchor_more_than_short_token_limit':True,
    'require_unused_nodes':True,
    'equation_citation_renumbering':True,
    'preserve_other_numeric_values':False,
    'preserve_negation':True,
    'preserve_math_operator_sequence':False,
    'math_matching':'ordered_lcs_if_either_side_is_math',
    'prose_matching':'multiset_overlap',
    'single_pass':True,
}
REF=re.compile(r'\b(?:eq(?:uation)?s?)\.?\s*\(?\s*\d+(?:\.\d+)*(?:[a-z])?\s*\)?',re.I)
TOKEN=re.compile(r'\d+(?:\.\d+)*|[^\W\d_]+|[^\w\s]',re.UNICODE)
NUMBER=re.compile(r'\d+(?:\.\d+)*\Z')
NEGATIONS={'not','no','never','neither','nor','without'}
OPERATORS=set('=+−-*/×÷<>≤≥≠≈∝→←⇒⇔∈∉⊂⊆∪∩∞∂∇∑∏√^_|!')
REF_TOKEN='equationreference'

def describe(text,stopwords):
    text=unicodedata.normalize('NFC',text.strip())
    refs=REF.findall(text)
    normalized=REF.sub(' '+REF_TOKEN+' ',text)
    raw=TOKEN.findall(normalized)
    math_mode=any(t in OPERATORS for t in raw) or any(any('\u0370'<=c<='\u03ff' for c in t) for t in raw)
    numeric=Counter(t for t in raw if NUMBER.fullmatch(t))
    negations=Counter(t.casefold() for t in raw if t.casefold() in NEGATIONS)
    operators=[t for t in raw if t in OPERATORS]
    tokens=[]
    for t in raw:
        if NUMBER.fullmatch(t):tokens.append(t)
        elif t.isalpha():
            if math_mode and len(t)==1:tokens.append(t) # Variable case and Greek symbols survive.
            else:
                w=t.casefold()
                if w not in stopwords or w in NEGATIONS:tokens.append(w)
        elif math_mode and (t in OPERATORS or t in '()[]{}'):tokens.append(t)
    return {'tokens':tokens,'numeric':numeric,'negations':negations,'operators':operators,
        'math_mode':math_mode,'equation_references':refs}

def lcs(a,b):
    previous=[0]*(len(b)+1)
    for x in a:
        current=[0]
        for j,y in enumerate(b,1):current.append(previous[j-1]+1 if x==y else max(previous[j],current[-1]))
        previous=current
    return previous[-1]

def similarity(a,b):
    # Numeric/operator tokens contribute ordinary matched or unmatched content.
    # No equality veto and no additional numeric/operator penalty are applied.
    if not a['tokens'] or not b['tokens']:return None,'empty_effective_content'
    if a['negations']!=b['negations']:return None,'negation_mismatch'
    if len(a['equation_references'])!=len(b['equation_references']):return None,'citation_structure_mismatch'
    x,y=a['tokens'],b['tokens']
    math_pair=a['math_mode'] or b['math_mode']
    matched=lcs(x,y) if math_pair else sum((Counter(x)&Counter(y)).values())
    special=(x==y==[REF_TOKEN] and bool(a['equation_references']) and bool(b['equation_references']))
    if matched<PARAMETERS['matched_effective_tokens_min'] and not special:return None,'too_little_effective_content'
    short=matched/min(len(x),len(y));long=matched/max(len(x),len(y))
    return {'score':2*matched/(len(x)+len(y)),'matched_effective_tokens':matched,
        'old_coverage':matched/len(x),'new_coverage':matched/len(y),
        'shorter_coverage':short,'longer_coverage':long,
        'coverage_pass':short+1e-12>=PARAMETERS['shorter_effective_coverage_min'] and long+1e-12>=PARAMETERS['longer_effective_coverage_min'],
        'old_effective_tokens':x,'new_effective_tokens':y,'equation_reference_exception':special,
        'old_equation_references':a['equation_references'],'new_equation_references':b['equation_references'],
        'matching':'ordered_lcs' if math_pair else 'multiset_overlap'},None

def restore(case,baseline):
    # Imported inside the function so the tokenizer/stopwords are the frozen core's.
    import model,residual_match
    baseline=set(map(tuple,baseline))
    ctx=residual_match.context(case,baseline)
    lengths={s:[len(model.tokenize(p['text'])) for p in case[s]] for s in ['old','new']}
    anchors=[(i,j) for i,j in ctx['anchors'] if min(lengths['old'][i],lengths['new'][j])>PARAMETERS['short_token_limit']]
    unused_old=set(ctx['original_unmatched_old']);unused_new=set(ctx['original_unmatched_new'])
    desc={s:{k:describe(case[s][k]['text'],model.STOP) for k in indices} for s,indices in [('old',unused_old),('new',unused_new)]}
    additions=[];considered=[];rejections=Counter()
    # Only intervals bounded on BOTH sides by real, unique verbatim long anchors.
    for interval,(left,right) in enumerate(zip(anchors,anchors[1:])):
        old=[i for i in range(left[0]+1,right[0]) if i in unused_old]
        new=[j for j in range(left[1]+1,right[1]) if j in unused_new]
        scores={};old_options=defaultdict(list);new_options=defaultdict(list)
        for i in old:
            for j in new:
                small=min(lengths['old'][i],lengths['new'][j])
                if not PARAMETERS['short_token_min']<=small<=PARAMETERS['short_token_limit']:
                    rejections['outside_existing_short_length_limit']+=1;continue
                sim,reason=similarity(desc['old'][i],desc['new'][j])
                if reason:rejections[reason]+=1;continue
                scores[i,j]=sim;old_options[i].append(((i,j),sim['score']));new_options[j].append(((i,j),sim['score']))
        for (i,j),sim in sorted(scores.items()):
            row={'edge':[i,j],**sim,'interval':interval,'left_anchor':list(left),'right_anchor':list(right),
                'old_model_tokens':lengths['old'][i],'new_model_tokens':lengths['new'][j]}
            if not sim['coverage_pass']:
                rejections['coverage_below_threshold']+=1;row['decision']='coverage_below_threshold';considered.append(row);continue
            alternatives_old=[score for edge,score in old_options[i] if edge!=(i,j)]
            alternatives_new=[score for edge,score in new_options[j] if edge!=(i,j)]
            margin_old=sim['score']-max(alternatives_old,default=0)
            margin_new=sim['score']-max(alternatives_new,default=0)
            row.update(old_best_margin=margin_old,new_best_margin=margin_new)
            if min(margin_old,margin_new)+1e-12<PARAMETERS['mutual_best_margin_min']:
                rejections['not_unambiguous_mutual_best']+=1;row['decision']='not_unambiguous_mutual_best';considered.append(row);continue
            row.update(decision='accepted',mechanism='anchored_normalized_short')
            considered.append(row);additions.append(row)
    extra={tuple(r['edge']) for r in additions}
    assert len(extra)==len(additions)==len({i for i,j in extra})==len({j for i,j in extra})
    assert {i for i,j in extra}<=unused_old and {j for i,j in extra}<=unused_new
    assert not ({i for i,j in extra}&{i for i,j in baseline})
    assert not ({j for i,j in extra}&{j for i,j in baseline})
    return {'edges':sorted(baseline|extra),'additions':additions,'considered_pairs':considered,
        'rejection_counts':dict(rejections),'long_anchor_count':len(anchors),'interval_count':max(0,len(anchors)-1),
        'existing_edges_preserved':True,'new_edges_use_only_previously_unused_nodes':True}
