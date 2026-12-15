"""Small live snapshot, restricted to project-owned runs."""
import json,os,sys
from pathlib import Path
from .common import ROOT,read,save

def display(data):
    if '--compact' in sys.argv:
        fields=['status','physical_steps','updates','physical_steps_per_s','parameters_finite']
        out={name:{k:v for k,v in data.get(name,{}).items() if k in fields} for name in ['plain','qcrac']}
        out.update(pipeline=data.get('pipeline'),data=data['data_progress'],
            evaluation_rows={k:data[k+'_evaluation_rows'] for k in ['key','development','independent']})
        print(json.dumps(out),flush=True)
    else:print(json.dumps(data),flush=True)

def main():
    data={}
    for name,path in [('plain',ROOT/'models/plain_sac_matched/status.json'),('qcrac',ROOT/'models/qcrac_sac/status.json'),('pipeline',ROOT/'pipeline_status.json')]:
        if path.exists():data[name]=read(path)
    progress=[read(p) for p in (ROOT/'recourse_data').glob('progress_*.json')]
    data['data_progress']=dict(states=sum(z['states'] for z in progress),branches=sum(z['rows'] for z in progress),
        slowest_wall_s=max((z['wall_s'] for z in progress),default=0))
    complete=ROOT/'recourse_data/completed.json'
    if complete.exists():
        receipt=read(complete)
        data['data_progress'].update(states=receipt['states'],branches=receipt['branches'],status='completed')
    for split in ['key','development','independent']:
        path=ROOT/'evaluation'/split
        data[split+'_evaluation_rows']=len(list(path.glob('*/rows/*.json')))
    data['load_average']=os.getloadavg()
    save(ROOT/'live_progress.json',data)
    status_path=Path('research/PROJECT_STATUS.json')
    prior=read(status_path) if status_path.exists() else {}
    # Observation after completion must not downgrade the final project state.
    if prior.get('stage')=='stage4b' and prior.get('status') in ['completed','analysis_completed_sync_pending']:
        display(data);return
    save(status_path,dict(stage='stage4b',status='in_progress',result_root=str(ROOT),
        formal_physical_steps=sum(data.get(k,{}).get('physical_steps',0) for k in ['plain','qcrac']),
        actual_updates=sum(data.get(k,{}).get('updates',0) for k in ['plain','qcrac']),
        data_progress=data['data_progress'],pipeline=data.get('pipeline'),
        prior_stage_preserved=True,automatic_next_stage=False,previous_status=str(ROOT/'prior_PROJECT_STATUS.json')))
    display(data)
if __name__=='__main__':main()
