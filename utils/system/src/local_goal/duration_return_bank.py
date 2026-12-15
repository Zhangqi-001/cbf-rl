"""Pool exact returns of different turning durations for one shared critic."""
from time import perf_counter

import numpy as np

from .rejoining_contract_bank import candidate_bank


def generate(public,horizons=(5,10),per_duration=2,speed_cap=1.5):
    began=perf_counter();candidates=[];details={};signatures=[]
    assert len(set(horizons))==len(horizons) and set(horizons)<={2,5,10}
    for horizon in horizons:
        before=perf_counter()
        _,options,bank=candidate_bank(public,per_duration,horizon,conditional=True,
            include_features=False,speed_cap=speed_cap,
            diverse=getattr(public,'diverse_return_candidates',False))
        details[str(horizon)]=dict(bank,measured_generation_ms=1000*(perf_counter()-before))
        for option in options:
            plan=option['plan'];u=plan.controls
            signature=u[np.linspace(1,len(u)-1,10,dtype=int)]/[3.,.65]
            if any(abs(signature-other).max()<1e-7 for other in signatures):
                continue
            plan.rejoin_detail['seed_horizon']=horizon
            candidates.append(dict(option,index=horizon*10000+option['index'],seed_horizon=horizon))
            signatures.append(signature)
    return None,candidates,dict(duration_library=list(horizons),per_duration=per_duration,
        by_duration=details,selected=[c['index'] for c in candidates],
        total_selected=len(candidates),compute_ms=1000*(perf_counter()-began),
        every_return_independently_verified=True,hidden_truth_used=False,
        persistent_certified=False)
