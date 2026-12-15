import numpy as np
from .common import ROOT,read,save,setup,features
from .env import QueueEnv
from .data import label

def main():
    setup();import torch
    from .evaluate import Policy
    from .value import load_value
    torch.set_num_threads(1);cfg=read('configs/stage4b.json');base=Policy(cfg,'frozen_sac').model
    value=load_value(ROOT/'models/recourse/value.pt');cases=[c for c in cfg['development_cases'] if c['seed'] in [1023,1241,1620011,1620023]]
    rows=[]
    for case in cases:
        env=None
        def callback(p,planner):
            x=features(env,p);a=base.predict(x[:72],deterministic=True)[0]
            if p['tick']%10==0:
                actions=np.clip(a+np.array([[0,0],[.18,.28],[.18,-.28],[-.22,0],[0,.48],[0,-.48]]),-1,1).astype(np.float32)
                with torch.no_grad():
                    xx=torch.as_tensor(np.tile(x,(6,1)));aa=torch.as_tensor(actions)
                    heads=value.predict_heads(xx,aa).numpy();scores=value.score(xx,aa).numpy()
                labels=[];diagnostics=[]
                for candidate in actions:
                    y,z=label(planner,p,candidate);labels.append(y);diagnostics.append(z)
                rows.append(dict(case_id=case['id'],tick=p['tick'],state=p['state'],queue=p['prefix'],
                    actions=actions,prediction=heads,score=scores,label=labels,diagnostics=diagnostics,
                    predicted_best=int(scores.argmax()),origin='lawful finite model forecast, not closed-loop counterfactual outcome'))
            return a
        script=read(f'results/stage4a_verification_20261106/latency_scripts/trace_frozen/{case["id"]}.json')
        env=QueueEnv(cfg,'frozen_sac',callback,script=script)
        try:
            env.reset(options={'case_seed':case['seed']})
            for _ in range(cfg['max_steps']):
                _,_,t,u,_=env.transition()
                if t or u:break
        finally:env.close()
    save(ROOT/'key_candidate_rankings.json',rows);print({'states':len(rows),'candidates':len(rows)*6})
if __name__=='__main__':main()
