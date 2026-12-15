"""Diagnostic single-request closed-loop branches on four development cases."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,features,setup,csv_write
from .evaluate import Policy,script_for
from .env import QueueEnv
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics

def run_branch(probe,index):
    setup();cfg=read('configs/stage4b.json');case=next(c for c in cfg['development_cases'] if c['id']==probe['case_id'])
    policy=Policy(cfg,'frozen_sac');env=None;seen=False;state_error=None
    def callback(packet,planner):
        nonlocal seen,state_error
        action=policy(features(env,packet))
        if packet['tick']==probe['tick']:
            state_error=float(np.max(abs(np.asarray(packet['state'])-probe['state'])))
            assert state_error<1e-6,('Forecast origin differs from actual baseline',probe['case_id'],probe['tick'],state_error)
            seen=True;return np.asarray(probe['actions'][index],np.float32)
        return action
    script,_=script_for(cfg,case,'trace_frozen');env=QueueEnv(cfg,'frozen_sac',callback,script=script)
    folder=ROOT/'branch_outcomes'/f'{case["id"]}_{probe["tick"]}'/f'action_{index}'
    for sub in ['rows','traces','events']:(folder/sub).mkdir(parents=True,exist_ok=True)
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy();records=[];began=time.perf_counter()
    try:
        for _ in range(cfg['max_steps']):
            _,_,term,trunc,_=env.transition();records.append(env.last_record)
            if term or trunc:break
        assert seen,'Chosen dispatch was not reached'
        row=finish_row(env,case,'frozen_sac',records,folder,initial,time.perf_counter()-began)
        row.update(extra_metrics(records,cfg),probe_tick=probe['tick'],probe_phase=probe['phase'],candidate=index,
            forecast=probe['prediction'][index],finite_model_label=probe['label'][index],predicted_score=probe['score'][index],
            probe_state_error=state_error,request=probe['actions'][index],
            actually_applied_steps=sum(z['applied_meta'].get('source')=='planner' and z['applied_meta'].get('origin_tick')==probe['tick'] for z in records),
            semantics='one actual request changed; subsequent requests use unchanged frozen lawful policy; evaluator truth only audits outcomes')
        save(folder/'result.json',row)
        if index==0:
            import gzip
            path=ROOT/'evaluation/key/trace_frozen/traces'/f'{case["id"]}_frozen_sac.jsonl.gz'
            with gzip.open(path,'rt',encoding='utf-8') as stream:reference=[json.loads(line) for line in stream]
            error=max(float(np.max(abs(np.r_[a['state_after'],a['physical_input']]-np.r_[b['state_after'],b['physical_input']]))) for a,b in zip(records,reference))
            assert len(records)==len(reference) and error<1e-6
            save(folder/'baseline_parity.json',dict(passed=True,maximum_error=error,steps=len(records)))
        return row
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();setup()
    data=read(ROOT/'key_candidate_rankings.json');probes=[]
    for case in sorted({z['case_id'] for z in data}):
        choices=[z for z in data if z['case_id']==case]
        early=min(choices,key=lambda z:abs(z['tick']-10))
        stopped=[z for z in choices if z['tick']>early['tick']+10 and z['state'][3]<.1]
        late=stopped[0] if stopped else min(choices,key=lambda z:abs(z['tick']-100))
        probes += [dict(early,phase='early_route'),dict(late,phase='first_sampled_rest' if stopped else 'later_window')]
    folder=ROOT/'branch_outcomes';folder.mkdir(exist_ok=True);save(folder/'definition.json',dict(probes=probes,
        independent_test_used=False,policy_updates=0,full_closed_loop_branches=len(probes)*6,
        semantics='single-request consequence under frozen subsequent policy; not a persistent viability oracle'))
    tasks=[];rows=[]
    for probe in probes:
        for index in range(6):
            path=folder/f'{probe["case_id"]}_{probe["tick"]}'/f'action_{index}/result.json'
            if path.exists():rows.append(read(path))
            else:tasks.append((probe,index))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(run_branch,*task) for task in tasks]):
            rows.append(future.result());save(folder/'status.json',dict(completed=len(rows),expected=len(probes)*6))
    summaries=[]
    for probe in probes:
        group={z['candidate']:z for z in rows if z['case_id']==probe['case_id'] and z['probe_tick']==probe['tick']}
        best=int(np.argmax(probe['score']));selected=best if probe['score'][best]-probe['score'][0]>.035 else 0
        labels=np.asarray(probe['label']);model_scores=.4*labels[:,0]*(.4*labels[:,1]+.6*labels[:,2])+1.2*labels[:,3]
        model_best=int(model_scores.argmax())
        summaries.append(dict(case_id=probe['case_id'],probe_tick=probe['tick'],phase=probe['phase'],
            predicted_selected=selected,predicted_score_gain=probe['score'][selected]-probe['score'][0],
            ungated_predicted_best=best,ungated_predicted_gain=probe['score'][best]-probe['score'][0],
            ungated_best_success=group[best]['success'],ungated_best_contact=group[best]['geometric_contact'],
            finite_label_best=model_best,finite_label_best_success=group[model_best]['success'],
            finite_label_best_contact=group[model_best]['geometric_contact'],
            baseline_success=group[0]['success'],selected_success=group[selected]['success'],
            baseline_contact=group[0]['geometric_contact'],selected_contact=group[selected]['geometric_contact'],
            baseline_wait=group[0]['waiting_s'],selected_wait=group[selected]['waiting_s'],
            selected_request_applied_steps=group[selected]['actually_applied_steps'],
            all_successful_candidates=[i for i in range(6) if group[i]['success']],
            all_contact_candidates=[i for i in range(6) if group[i]['geometric_contact']]))
    save(folder/'analysis.json',summaries);csv_write(folder/'summary.csv',rows)
    save(folder/'completed.json',dict(episodes=len(rows),probes=len(probes),policy_updates=0,
        baseline_parity_checks=len(list(folder.glob('*/action_0/baseline_parity.json')))))
    print(dict(episodes=len(rows),probes=len(probes),source='development only'),flush=True)

if __name__=='__main__':main()
