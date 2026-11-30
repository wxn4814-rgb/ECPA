"""Original solver, with the documented empty-zero-cost-pair postcheck fix only."""
import inspect
import model

def solve(case, evidence, use_groups=True, time_limit=120):
    source=inspect.getsource(model.solve)
    old="assert reached == set(g), 'Disconnected group should be dominated by its component partition'"
    new="assert reached == set(g) or (len(g) == 2 and group_cost(len(g)) == 0 and not any(i in g and n + j in g for i, j in chosen)), 'Nonempty or positive-cost disconnected group remains forbidden'"
    assert source.count(old)==1
    source=source.replace(old,new)
    namespace=dict(model.__dict__)
    original_milp=model.milp
    def bounded_milp(*args,**kwargs):
        kwargs['options']={**kwargs.get('options',{}),'time_limit':time_limit,'mip_rel_gap':0}
        return original_milp(*args,**kwargs)
    namespace['milp']=bounded_milp
    exec(compile(source,'<original_r117_with_postcheck_fix>','exec'),namespace)
    return namespace['solve'](case,evidence,use_groups)
