"""Frozen-model full-start comparison, conditional on the declared value gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import time

from .common import read,save,sha,csv_write
from .expanded_intervention_benchmark import warm_worker
from .anchored_closed_loop import contrasts


def job(case,profile,method,cfg,models,output):
    from .joint_recourse_benchmark import job as original_job
    from .route_option_analysis import raw_trace
    from . import joint_recourse
    from .decision_consequence import ConsequenceEnv
    from .decision_consequence_model import Selector,choose
    saved_class=joint_recourse.JointRecourseEnv
    if method in models:
        class LoggedSelector(Selector):
            def __call__(self,x,d,original,static):
                self.scores,self.heads=self.model.numpy_scores(x,d,original)
                return choose(self.scores,original)

        class ValueEnv(ConsequenceEnv):
            selector_requires_new_candidate=True

            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.consequence_selector=LoggedSelector(models[method]['best_checkpoint'])

            def decide(self,observation):
                began=time.perf_counter()
                control,timing=super().decide(observation)
                event=timing['decision_consequence']
                if event is not None and event['original_index'] is not None and len(event['options'])>1:
                    event.update(predicted_scores=self.consequence_selector.scores.tolist(),
                        predicted_heads=self.consequence_selector.heads.tolist())
                timing['measured_controller_wall_ms']=1000*(time.perf_counter()-began)
                timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
                return control,timing
        # The existing job factory controls the same exact executor and row
        # metrics. This per-process temporary class injection adds only the
        # lawful value selector; original policy and methods are unchanged.
        joint_recourse.JointRecourseEnv=ValueEnv
    try:
        row=original_job(case,profile,method,cfg,output)
    finally:
        joint_recourse.JointRecourseEnv=saved_class
    events=[r['timing'].get('decision_consequence') for r in raw_trace(row)]
    events=[e for e in events if e is not None]
    row.update(value_decision_events=len(events),
        value_inferences=sum(e['inference_ms']>0 for e in events),
        value_nonoriginal_choices=sum(e['original_index'] is not None and e['selected_index']!=e['original_index'] for e in events),
        value_model=models.get(method),scope='development_full_start_learned_consequences')
    save(row['source_row'],row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/local_decision_consequence_20261109.json')
    p.add_argument('--models',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    cfg=read(args.config)
    fitted=read(Path(args.models)/'completed.json')
    assert fitted['primary_development_gate_passed'],'No full-start promotion after failed validation'
    models={r['variant']:r for r in fitted['variants']}
    assert all(sha(r['best_checkpoint'])==r['checkpoint_sha256'] for r in models.values())
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    sources=['src/local_goal/decision_consequence.py','src/local_goal/decision_consequence_model.py',
        'src/local_goal/joint_recourse_benchmark.py',__file__]
    save(output/'declaration.json',dict(config=args.config,config_sha256=sha(args.config),
        model_manifest_sha256=sha(Path(args.models)/'completed.json'),models=models,
        cases=cfg['evaluation_cases'],methods=cfg['evaluation_methods'],profiles=cfg['evaluation_profiles'],
        source_sha256={s:sha(s) for s in sources},declared_at=datetime.now(timezone.utc).isoformat(),
        online_learning_scope='original and new checked candidates both exist, matching branch data; other decisions retain original static selector',
        new_map_results_at_declaration=0,independent_test=False,new_actor_updates=0))
    tasks=[]
    for case in cfg['evaluation_cases']:
        for profile in cfg['evaluation_profiles']:
            for method in cfg['evaluation_methods']:
                for name in ['rows','traces','events']:
                    (output/method/profile/name).mkdir(parents=True,exist_ok=True)
                tasks.append((case,profile,method,cfg,models,str(output)))
    spawn=multiprocessing.get_context('spawn')
    start=time.perf_counter()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=spawn,initializer=warm_worker,
            initargs=(spawn.Lock(),str(output/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            rows.append(future.result())
            status=dict(state='running',completed=len(rows),expected=len(tasks),
                physical_intervals=sum(r['steps'] for r in rows),elapsed_s=time.perf_counter()-start)
            save(output/'status.json',status)
            if len(rows)%10==0 or len(rows)==len(tasks):
                print(status,flush=True)
    csv_write(output/'summary.csv',rows)
    comparisons=[contrasts(rows,'joint_value',c) for c in ['detected_rule','joint_choice']]
    counts=[]
    for method in cfg['evaluation_methods']:
        selected=[r for r in rows if r['method']==method]
        counts.append(dict(method=method,episodes=len(selected),success=sum(r['success'] for r in selected),
            contact=sum(r['geometric_contact'] for r in selected),timeout=sum(r['timeout'] for r in selected)))
    result=dict(status,state='completed',methods=counts,contrasts=comparisons,
        maximum_accepted_application_error=max(r['application_check']['maximum_accepted_application_error'] for r in rows),
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False,full_async_wall_clock_revalidated=False,
        persistent_certificate_coverage=0,scientific_goal_achieved=False)
    save(output/'completed.json',result);save(output/'status.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
