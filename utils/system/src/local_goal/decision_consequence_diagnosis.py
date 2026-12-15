"""Post hoc actual one-deviation rollouts at every changed task/contact case."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import read,save,sha,csv_write,load_base
from .decision_consequence import ConsequenceEnv
from .decision_consequence_data import same_event,labels
from .expanded_intervention_benchmark import warm_worker
from .exact_cache import install
from .intervention_data import write_trace
from .remainder_release_data import clone,run,error
from .route_option_analysis import raw_trace
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def job(pair,cfg,output):
    install()
    case=next(c for c in cfg['evaluation_cases'] if c['id']==pair['case_id'])
    profile,tick=pair['profile'],pair['first_exact_dispatch_difference_tick']
    assert tick is not None
    primary=raw_trace(dict(trace=pair['primary_trace']))
    baseline=raw_trace(dict(trace=pair['baseline_trace']))
    selected_event=primary[tick]['timing']['decision_consequence']
    assert selected_event is not None and selected_event['inference_ms']>0
    target,static,original=(selected_event[k] for k in ['selected_index','static_index','original_index'])
    folder=Path(output)/case['id']/profile
    folder.mkdir(parents=True,exist_ok=False)
    controller=FrozenController(load_base('cuda'))
    class Env(ConsequenceEnv):
        parameters=cfg['parameters']
        entry_parameters=cfg['entry_parameters']
        choice_method='joint_choice'
    script,_=script_for(read(cfg['base_config']),case,profile)
    env=Env(read(cfg['base_config']),'frozen_sac',controller,script=script)
    controller.env=env
    env.conditional_selector=lambda x,d:4 if d[0,24]>.5 else 0
    env.probe_ticks=(tick,)
    env.reset(options=dict(case_seed=case['seed'],dynamic_seed=case['dynamic_seed']))
    prefix=[]
    while env.tick<tick:
        env.transition();prefix.append(env.last_record)
    assert error(prefix,baseline[:tick])==0. and error(prefix,primary[:tick])==0.
    snapshot=clone(env)
    outcomes={}
    actual=0
    for a in sorted({target,static,original}):
        if a==static:
            records=baseline[tick:]
            result=labels(env,records,cfg['parameters']['moving_prefix_ticks'])
            result.update(reused_baseline_suffix=True,trace=pair['baseline_trace'],trace_start=tick)
        else:
            branch=clone(snapshot)
            branch.force_decision=(tick,selected_event['phase'],a)
            try:
                records=run(branch)
                assert branch.force_consumed
                same_event(selected_event,records[0]['timing']['decision_consequence'])
                result=labels(branch,records,cfg['parameters']['moving_prefix_ticks'])
                trace,digest=write_trace(folder/f'one_choice_{a}_then_static.jsonl.gz',records)
                result.update(reused_baseline_suffix=False,trace=trace,trace_sha256=digest,trace_start=0)
                actual+=len(records)
            finally:
                branch.close()
        assert result['first_input']==baseline[tick]['physical_input']
        assert result['first_state_after']==baseline[tick]['state_after']
        outcomes[str(a)]=result
    learned=labels(env,primary[tick:],cfg['parameters']['moving_prefix_ticks'])
    observed_difference=outcomes[str(target)]['utility']-outcomes[str(static)]['utility']
    predicted_difference=selected_event['predicted_scores'][target]-selected_event['predicted_scores'][static]
    result=dict(case_id=case['id'],map_group=case['map_group'],profile=profile,tick=tick,
        source_pair=pair,selected=target,static=static,original=original,
        selected_kind=selected_event['options'][target]['kind'],static_kind=selected_event['options'][static]['kind'],
        predicted_gain_vs_static=predicted_difference,one_choice_gain_vs_static=observed_difference,
        repeated_policy_gain_vs_static=learned['utility']-outcomes[str(static)]['utility'],
        prediction_sign_wrong_in_observed_future=bool(predicted_difference>0 and observed_difference<0),
        one_choice_then_static=outcomes,actual_repeated_learned=learned,
        reference_prefix_intervals=len(prefix),actual_new_branch_intervals=actual,
        current_future_only=True,posthoc_diagnostic=True,policy_or_weights_changed=False,
        prefix_physical_error=0.,first_committed_interval_preserved=True)
    save(folder/'completed.json',result)
    snapshot.close();env.close()
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    root=Path(args.root)
    cfg=read('configs/local_decision_consequence_20261109.json')
    pairs=read(root/'analysis/paired_full_start_outcomes.json')
    cases=sorted([r for r in pairs if r['comparator']=='joint_choice' and
        (r['success_gained'] or r['success_lost'] or r['contact_added'] or r['contact_removed'])],
        key=lambda r:(r['case_id'],r['profile']))
    output=root/'posthoc_one_choice'
    output.mkdir(exist_ok=False)
    save(output/'declaration.json',dict(declared_at=datetime.now(timezone.utc).isoformat(),cases=cases,
        selection='all success/contact changed cases vs static joint, first exactly different dispatch',
        branch_rule='one selected/original action then frozen static continuation, static suffix reused',
        source=__file__,source_sha256=sha(__file__),results_at_declaration=0,
        model_or_policy_adjustment_allowed=False,posthoc_not_independent_test=True))
    spawn=multiprocessing.get_context('spawn')
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=spawn,initializer=warm_worker,
            initargs=(spawn.Lock(),str(output/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,pair,cfg,str(output)) for pair in cases]):
            result=future.result();rows.append(result)
            print({k:result[k] for k in ['case_id','profile','tick','selected_kind','static_kind',
                'predicted_gain_vs_static','one_choice_gain_vs_static','repeated_policy_gain_vs_static']},flush=True)
    summary=dict(cases=len(rows),new_actual_physical_intervals=sum(
        r['reference_prefix_intervals']+r['actual_new_branch_intervals'] for r in rows),
        prediction_sign_errors=sum(r['prediction_sign_wrong_in_observed_future'] for r in rows),
        single_choice_already_negative=sum(r['one_choice_gain_vs_static']<0 for r in rows),
        repeated_policy_negative_after_nonnegative_single_choice=sum(
            r['repeated_policy_gain_vs_static']<0 and r['one_choice_gain_vs_static']>=0 for r in rows),
        posthoc_only=True,weights_changed=False,new_optimizer_updates=0,
        rows=rows)
    save(output/'completed.json',summary)
    print({k:v for k,v in summary.items() if k!='rows'},flush=True)


if __name__=='__main__':
    main()
