"""Promote frozen paired comparison models only after the new-map gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import multiprocessing
from pathlib import Path
import time

from .common import read,save,sha,csv_write
from .expanded_intervention_benchmark import warm_worker


def job(case,profile,method,cfg,models,output):
    from . import joint_recourse
    from .joint_recourse_benchmark import job as baseline_job
    from .decision_consequence import ConsequenceEnv
    from .static_pair_model import StaticPairSelector
    from .decision_consequence_model import Selector
    from .route_option_analysis import raw_trace
    original=joint_recourse.JointRecourseEnv
    learned=method in ['static_pair','mean_only','no_task_value','no_explicit_queue','legacy_value']
    if learned:
        class Env(ConsequenceEnv):
            selector_requires_new_candidate=True

            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.consequence_selector=(Selector(cfg['prior_model']) if method=='legacy_value' else
                    StaticPairSelector(models['static_pair' if method=='mean_only' else method],
                                       cfg['learning']['decision'],mode=method))

            def decide(self,observation):
                began=time.perf_counter()
                u,timing=super().decide(observation)
                event=timing['decision_consequence']
                if event is not None and event['inference_ms']>0 and method!='legacy_value':
                    selector=self.consequence_selector
                    event.update(paired_utility_min=selector.lower.tolist(),paired_utility_mean=selector.mean.tolist(),
                        paired_contact_added_max=selector.upper_added.tolist(),eligible=selector.eligible.tolist())
                timing['measured_controller_wall_ms']=1000*(time.perf_counter()-began)
                timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
                return u,timing
        joint_recourse.JointRecourseEnv=Env
    try:
        row=baseline_job(case,profile,method,cfg,output)
    finally:
        joint_recourse.JointRecourseEnv=original
    records=raw_trace(row)
    events=[r['timing'].get('decision_consequence') for r in records]
    events=[e for e in events if e is not None and e['inference_ms']>0]
    row.update(learned_comparisons=len(events),switched_from_static=sum(e['selected_index']!=e['static_index'] for e in events),
        no_valid_backup_steps=sum(r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in records),
        model_checkpoints=models.get('static_pair' if method=='mean_only' else method),
        development_frozen_model_evaluation=True,independent_test=False)
    save(row['source_row'],row)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/local_static_pair_20261109.json')
    args=parser.parse_args();cfg=read(args.config);root=Path(cfg['result_root'])
    assert not (root/'release_manifest.json').exists()
    assert read(root/'analysis/validation_gate.json')['passed']
    fitted=read(root/'models/completed.json')
    assert all(sha(m['checkpoint'])==m['checkpoint_sha256'] for m in fitted['members'])
    models={v:[m['checkpoint'] for m in fitted['members'] if m['variant']==v] for v in fitted['variants']}
    folder=root/'full_start';folder.mkdir(exist_ok=False)
    sources=[__file__,'src/local_goal/static_pair_model.py','src/local_goal/joint_recourse_benchmark.py',
             'src/local_goal/decision_consequence.py']
    save(folder/'definition.json',dict(config=args.config,config_sha256=sha(args.config),
        model_manifest_sha256=sha(root/'models/completed.json'),
        source_sha256={p:sha(p) for p in sources},started_at=datetime.now(timezone.utc).isoformat(),
        methods=cfg['evaluation_methods'],cases=cfg['evaluation_cases'],profiles=cfg['evaluation_profiles'],
        new_map_results_at_declaration=0,independent_test=False,new_actor_updates=0))
    tasks=[]
    for method in cfg['evaluation_methods']:
        for case in cfg['evaluation_cases']:
            for profile in cfg['evaluation_profiles']:
                for name in ['rows','traces','events']:
                    (folder/method/profile/name).mkdir(parents=True,exist_ok=True)
                tasks.append((case,profile,method,cfg,models,str(folder)))
    context=multiprocessing.get_context('spawn');began=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=context,initializer=warm_worker,
                            initargs=(context.Lock(),str(folder/'worker_startup.jsonl'))) as pool:
        for result in as_completed([pool.submit(job,*t) for t in tasks]):
            rows.append(result.result())
            state=dict(state='running',completed=len(rows),expected=len(tasks),
                actual_physical_intervals=sum(r['steps'] for r in rows),elapsed_s=time.perf_counter()-began)
            save(folder/'status.json',state)
            if len(rows)%14==0 or len(rows)==len(tasks):print(state,flush=True)
    csv_write(folder/'summary.csv',rows)
    save(folder/'completed.json',dict(state,state='completed',new_actor_updates=0,new_sac_training_steps=0,
        maximum_accepted_application_error=max(r['application_check']['maximum_accepted_application_error'] for r in rows),
        independent_test=False))


if __name__=='__main__':
    main()
