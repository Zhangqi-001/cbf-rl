"""Map-grouped conditional task effects; oracle quantities are offline only."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, csv_write


def groups(roots):
    rows=[]
    identities=set()
    for root in roots:
        definition=read(Path(root)/'definition.json')
        horizon=read(definition['config'])['parameters']['moving_prefix_ticks']
        for path in sorted(Path(root).glob('*/*/group_*.json')):
            g=read(path)
            identity=(g['case_id'],g['profile'],g['tick'],g['phase'])
            assert identity not in identities,identity
            identities.add(identity)
            ys=np.asarray([[[o['utility'],o['success'],o['contact'],o['timeout'],
                o['next_dispatch_full_original_window'],
                bool(o['next_dispatch_full_original_window'] or o['next_dispatch_checked_absolute_segment'] or
                     o['next_dispatch_original_remaining_window']),o['waiting_s'],o['steps'],
                o['no_valid_backup_steps']] for o in f['outcomes']] for f in g['futures']],float)
            observed=np.asarray([[o['steps']>horizon for o in f['outcomes']] for f in g['futures']],bool)
            mean=ys.mean(0)
            # Legacy raw outcomes retain their terminal-clipped diagnostic.
            # A terminated branch does not observe a later dispatch window.
            for j in [4,5]:
                mean[:,j]=(ys[:,:,j]*observed).sum(0)/observed.sum(0).clip(1)
            head_weight=np.ones((len(mean),5),np.float32)
            head_weight[:,3:]=observed.mean(0)[:,None]
            rows.append(dict(path=path.as_posix(),case_id=g['case_id'],map_group=g['map_group'],
                split=g['data_split'],profile=g['profile'],tick=g['tick'],phase=g['phase'],
                x=np.asarray(g['event']['x'],np.float32),d=np.asarray(g['event']['descriptors'],np.float32),
                original=g['event']['original_index'],static=g['event']['static_index'],
                y=mean,future_y=ys,options=g['event']['options'],head_weight=head_weight,
                future_next_observed=observed,next_window_offset_ticks=horizon,
                prefix=np.asarray(g['immediate_prefix_labels'],float),
                window=np.asarray(g['full_window_labels'],float)))
    return rows


def map_mean(rows,values):
    by=defaultdict(list)
    for row,value in zip(rows,values):
        by[row['map_group']].append(float(value))
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def evaluate_choices(rows,indices):
    selected=np.asarray([r['y'][i] for r,i in zip(rows,indices)])
    original=np.asarray([r['y'][r['original']] for r in rows])
    static=np.asarray([r['y'][r['static']] for r in rows])
    result=dict(states=len(rows),maps=len({r['map_group'] for r in rows}),
        switched_from_original=int(sum(i!=r['original'] for r,i in zip(rows,indices))),
        selected_mean_success=float(selected[:,1].mean()),selected_mean_contact=float(selected[:,2].mean()),
        original_mean_success=float(original[:,1].mean()),original_mean_contact=float(original[:,2].mean()),
        selected_map_mean_utility=map_mean(rows,selected[:,0]))
    for label,base in [('original',original),('static',static)]:
        delta=selected-base
        result.update({f'map_utility_delta_vs_{label}':map_mean(rows,delta[:,0]),
            f'state_mean_utility_delta_vs_{label}':float(delta[:,0].mean()),
            f'successes_gained_vs_{label}':float(np.maximum(delta[:,1],0).sum()),
            f'successes_lost_vs_{label}':float(np.maximum(-delta[:,1],0).sum()),
            f'contacts_added_vs_{label}':float(np.maximum(delta[:,2],0).sum()),
            f'contacts_removed_vs_{label}':float(np.maximum(-delta[:,2],0).sum()),
            f'map_contact_delta_vs_{label}':map_mean(rows,delta[:,2])})
    return result


def diagnostic(rows):
    records=[]
    for g in rows:
        y=g['y']
        original=y[g['original']]
        best=int(np.argmax(y[:,0]))
        worst=int(np.argmin(y[:,0]))
        delta=y-original
        future=g['future_y']
        signs=future[:,:,1]-future[:,g['original']:g['original']+1,1]
        records.append(dict(path=g['path'],case_id=g['case_id'],profile=g['profile'],
            map_group=g['map_group'],split=g['split'],tick=g['tick'],phase=g['phase'],
            candidates=len(y),futures=len(future),original=g['original'],static=g['static'],
            best_expected_utility=best,worst_expected_utility=worst,
            best_delta=float(delta[best,0]),worst_delta=float(delta[worst,0]),
            any_success_gain=bool(np.any(delta[:,1]>0)),any_success_loss=bool(np.any(delta[:,1]<0)),
            any_contact_added=bool(np.any(delta[:,2]>0)),any_contact_removed=bool(np.any(delta[:,2]<0)),
            candidate_success_changes=bool(np.ptp(y[:,1])>0),
            candidate_contact_changes=bool(np.ptp(y[:,2])>0),
            alternative_future_success_sign_disagreement=bool(len(future)>1 and
                np.any((signs.max(0)>0)&(signs.min(0)<0))),
            future_changes_candidate_success=bool(np.ptp(future[:,:,1],axis=0).max()>0),
            original_expected_success=float(original[1]),original_expected_contact=float(original[2]),
            static_expected_success=float(y[g['static'],1]),
            oracle_expected_success=float(y[best,1]),oracle_expected_contact=float(y[best,2])))
    summary={}
    for split in ['training','validation']:
        selected=[r for r in rows if r['split']==split]
        rr=[r for r in records if r['split']==split]
        if not rr:
            continue
        summary[split]=dict(states=len(rr),maps=len({r['map_group'] for r in rr}),
            candidate_decisions=sum(r['candidates'] for r in rr),paired_outcomes=sum(r['candidates']*r['futures'] for r in rr),
            phase_counts=dict(Counter(r['phase'] for r in rr)),
            any_success_gain_states=sum(r['any_success_gain'] for r in rr),
            any_success_loss_states=sum(r['any_success_loss'] for r in rr),
            success_gain_maps=len({r['map_group'] for r in rr if r['any_success_gain']}),
            success_loss_maps=len({r['map_group'] for r in rr if r['any_success_loss']}),
            any_contact_added_states=sum(r['any_contact_added'] for r in rr),
            any_contact_removed_states=sum(r['any_contact_removed'] for r in rr),
            future_success_changes=sum(r['future_changes_candidate_success'] for r in rr),
            exact_input_future_success_sign_disagreements=sum(r['alternative_future_success_sign_disagreement'] for r in rr),
            prefix_positive=int(sum(r['prefix'].sum() for r in selected)),
            window_positive=int(sum(r['window'].sum() for r in selected)),
            unobserved_next_dispatch_outcomes=int(sum((~r['future_next_observed']).sum() for r in selected)),
            original=evaluate_choices(selected,[r['original'] for r in selected]),
            static=evaluate_choices(selected,[r['static'] for r in selected]),
            offline_sample_oracle=evaluate_choices(selected,[int(np.argmax(r['y'][:,0])) for r in selected]))
    train=summary.get('training',{})
    gate=bool(train.get('any_success_gain_states',0)>=4 and train.get('any_success_loss_states',0)>=4
        and train.get('success_gain_maps',0)>=2 and train.get('success_loss_maps',0)>=2)
    return dict(splits=summary,data_learning_gate_passed=gate,states=len(rows),
        maps=len({r['map_group'] for r in rows}),
        oracle_uses_offline_future_labels=True,oracle_is_not_online_policy=True,
        exact_legal_input_identity_only_within_same_state_futures=True,
        repeated_states_within_map_are_not_independent=True,independent_test=False),records


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',nargs='+',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    data=groups(args.data)
    result,rows=diagnostic(data)
    save(root/'data_summary.json',result)
    csv_write(root/'state_effects.csv',rows)
    print(result,flush=True)


if __name__ == '__main__':
    main()
