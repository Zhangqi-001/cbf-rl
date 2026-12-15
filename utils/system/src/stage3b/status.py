"""Small live snapshot for this stage's sequential CPU jobs."""
import csv
import json
from pathlib import Path

root=Path('results/stage3b_20261105')
for method in ['primitive_post_filter','primitive_pre_mask']:
    folder=root/f'formal_{method}';path=folder/'status.json'
    if not path.exists():print(json.dumps(dict(method=method,status='not_started')));continue
    raw=json.loads(path.read_text());keys=['status','steps','wall_s','interactions_per_second','other_cpu_cores','pause_per_vector_step_s','invalid_with_options','collision_flag_steps',
        'certified_collision_flags','max_prediction_error','fixed_1e7_prediction_exceedances']
    out={k:raw[k] for k in keys if k in raw};out['method']=method
    if (folder/'episodes.csv').exists():
        episodes=list(csv.DictReader((folder/'episodes.csv').open()));recent=episodes[-50:]
        out.update(completed_episodes=len(episodes),recent_episodes=len(recent),recent_success=sum(r['success']=='True' for r in recent),
            recent_mean_return=sum(float(r['reward']) for r in recent)/len(recent),collision_episodes=sum(r['collision']=='True' for r in episodes))
    if 'training_totals' in raw:out.update(collision_episodes=raw['training_totals']['collision_flag_steps'],
        invalid_with_options=raw['training_totals']['invalid_with_options'],certified_collision_flags=raw['training_totals']['certified_collision_flags'])
    print(json.dumps(out))
evaluation=root/'evaluation'
if evaluation.exists():print(json.dumps(dict(completed_evaluation_batches=len(list(evaluation.glob('*/*/finished.json'))),completed_evaluation_episodes=len(list(evaluation.glob('*/*/rows/*.json'))))))
if evaluation.exists():
    completed=[]
    for path in sorted(evaluation.glob('*/*/finished.json')):
        rows=[json.loads(p.read_text()) for p in (path.parent/'rows').glob('*.json')]
        completed.append(dict(split=path.parent.parent.name,method=path.parent.name,n=len(rows),success=sum(r['success'] for r in rows),flags=sum(r['collision'] for r in rows)))
    print(json.dumps(dict(evaluation_results=completed)))
