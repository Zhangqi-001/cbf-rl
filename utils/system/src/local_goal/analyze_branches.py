"""Inspect within-state consequences and verify no-op closed-loop parity."""
import argparse
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,csv_write


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',default=str(ROOT/'branches/key'))
    args=parser.parse_args();folder=Path(args.folder)
    files=sorted(folder.glob('*_trace_*_[0-9][0-9][0-9].json'));groups=[read(p) for p in files]
    assert groups
    rows=[];parity=[]
    for group in groups:
        base=group[0];key=base['case_id'];success=[r['candidate'] for r in group if r['success']]
        avoid_contact=[r['candidate'] for r in group if not r['contact']]
        best=max(group,key=lambda r:r['task_value'])
        rows.append(dict(case_id=key,probe_tick=base['probe_tick'],baseline_success=base['success'],
            baseline_contact=base['contact'],baseline_finish_s=base['finish_tick']*.1,
            successful_candidates=success,contact_free_candidates=avoid_contact,
            oracle_candidate=best['candidate'],oracle_descriptor=best['descriptor'],
            oracle_success=best['success'],oracle_contact=best['contact'],
            oracle_finish_s=best['finish_tick']*.1,oracle_applied_steps=best['actual_applications'],
            utility_spread=float(np.ptp([r['task_value'] for r in group]))))
        reference=Path('results/stage4b_20261107/evaluation/key/trace_frozen/rows')/f'{key}_frozen_sac.json'
        if reference.exists():
            original=read(reference)
            assert base['success']==original['success'] and base['contact']==original['geometric_contact']
            assert base['finish_tick']==original['steps'],(key,base['probe_tick'])
            parity.append(dict(case_id=key,probe_tick=base['probe_tick'],full_terminal_parity=True))
    summary=dict(states=len(groups),branches=sum(map(len,groups)),
        success_disagreement_states=sum(len({r['success'] for r in g})>1 for g in groups),
        contact_disagreement_states=sum(len({r['contact'] for r in g})>1 for g in groups),
        no_op_complete_terminal_parity_checks=len(parity),
        interpretation='oracle choices are offline diagnostics, not an online controller or a proof of arbitrary maneuver avoidability',rows=rows)
    save(folder/'analysis.json',summary);csv_write(folder/'summary.csv',rows)
    print({k:v for k,v in summary.items() if k!='rows'},flush=True)


if __name__=='__main__':main()
