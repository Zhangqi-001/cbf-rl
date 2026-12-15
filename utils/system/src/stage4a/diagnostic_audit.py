"""Correct diagnostic-prefix rate accounting without changing saved runs."""
import gzip,json
from pathlib import Path
import numpy as np
from .diagnose import trace,OLD

ROOT=Path('results/stage4a_20261106')


def main():
    folder=ROOT/'early_counterfactual';rows=[]
    cfg=json.loads(Path('configs/stage4a.json').read_text())
    for file in sorted((folder/'rows').glob('*.json')):
        row=json.loads(file.read_text());records=trace(row['trace'])
        old=trace(OLD/'traces'/f'{row["original_case"]}_delay_aware_feedback_backup.jsonl.gz')
        tick=round(row['branch_start_s']/cfg['dt'])
        prev=old[tick-1]['action'] if tick else [0.,0.]
        inputs=np.array([r['physical_input'] for r in records]);delta=np.diff(np.vstack([prev,inputs]),axis=0)
        violations=int(np.any(abs(delta)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum())
        assert violations==0,(file,violations)
        rows.append(dict(case_id=row['case_id'],original_case=row['original_case'],branch_start_s=row['branch_start_s'],
            intervention=row['intervention'],success=row['success'],geometric_contact=row['geometric_contact'],
            timeout=row['timeout'],prefix_state_error=float(np.max(abs(np.array(records[0]['state'])-old[tick]['state']))),
            physical_rate_violations=violations,previous_physical_control=prev,
            corrected_tv=float(np.linalg.norm(delta/[3.5,1.3],axis=1).sum()),
            absolute_contact_s=None if row['first_dynamic_contact_s'] is None else row['first_dynamic_contact_s']+row['branch_start_s']))
    assert len(rows)==20 and max(r['prefix_state_error'] for r in rows)==0
    result=dict(episodes=len(rows),rows=rows,physical_rate_violations=0,
        note='Original diagnostic CSV first delta used zero despite retained nonzero prefix control; corrected here from prior physical interval. Saved trajectories unchanged.',
        counts_in_formal=False)
    (ROOT/'counterfactual_prefix_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()
