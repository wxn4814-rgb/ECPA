"""R117 final candidate: cross-edge token competition, no explicit group decisions.

Only document text/order is used. Split/merge/regroup structures remain possible
as connected components of the selected many-to-many alignment graph.
"""
from pathlib import Path
from collections import Counter
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'frozen_code'))
import candidate
import optimizer
import retained
from residual_match import restore

CONFIG={'candidate':'residual','placement':True,'competition':True,'use_groups':False,
        'whole_retention':True,'short_local_fee':True,'short_token_limit':10,
        'solver_time_limits':[120,300],'mip_rel_gap':0}

def predict_case(case):
    """Return named paragraph edges and diagnostics for one document pair."""
    start=time.perf_counter()
    for side in ['old','new']:
        assert len({p['id'] for p in case[side]})==len(case[side])
        assert all(isinstance(p['text'],str) for p in case[side])
    candidates=candidate.generate(case)
    evidence=retained.build_evidence(case,candidates)
    attempts=[];result=None
    for limit in CONFIG['solver_time_limits']:
        begin=time.perf_counter()
        try:
            # Do not use retained.USE_GROUPS: retained is only the evidence builder.
            result=optimizer.solve(case,evidence,use_groups=False,time_limit=limit)
            attempts.append({'limit':limit,'status':'optimal','seconds':time.perf_counter()-begin});break
        except RuntimeError as exc:
            attempts.append({'limit':limit,'status':'failed','error':str(exc),'seconds':time.perf_counter()-begin})
            if not str(exc).startswith('No certified optimum: 1:'):raise
    if result is None:raise RuntimeError('No certified optimum after fixed retries: '+str(attempts))
    assert result['solver_status']==0 and result['mip_gap']<1e-10
    assert not result['groups'] and result['group_charge']==0 and result['group_proposals']==0
    used=Counter()
    for t in result['traces']:
        i,j=t['edge']
        used.update((0,i,p) for p in t['old_counted_positions'])
        used.update((1,j,p) for p in t['new_counted_positions'])
    assert max(used.values(),default=0)<=1
    core=set(map(tuple,result['edges']));assert core<=set(candidates)
    restored=restore(case,core,whole=True,short=True)
    names={s:[p['id'] for p in case[s]] for s in ['old','new']}
    convert=lambda edges:sorted([names['old'][i],names['new'][j]] for i,j in edges)
    for a in restored['additions']:
        i,j=a['edge'];a['edge_ids']=[names['old'][i],names['new'][j]]
    return {'status':'ok','edges':convert(restored['edges']),'core_edges':convert(core),'additions':restored['additions'],
        'candidate_edges':convert(candidates),'candidate_count':len(candidates),'anchor_count':restored['anchor_count'],
        'diagnostics':{k:v for k,v in result.items() if k not in ['edges','traces','groups','group_modes']},
        'capacity_check':True,'explicit_groups_disabled':True,'attempts':attempts,'seconds':time.perf_counter()-start}
