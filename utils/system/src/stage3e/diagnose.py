"""Compact temporal evidence for historical, gained and lost original-start cases."""
import json
import numpy as np
from .analyze import ROOT,METHODS,read,trace


def compact(z):
    q=z['timing']
    return dict(t=z['t'],state=z['state'],state_after=z['state_after'],action=z['action'],
        support_edges=len(z['active_support_edges']),detected_ever=z['detected_ever'],
        scope=q['continuation_scope'],executor_ms=q['executor_ms'],complete_chain_ms=q['complete_chain_ms'],
        accepted=q['planner_accepted'],stale=q['stale_rejected'],feedback=q['feedback_takeover'])


def main():
    assert (ROOT/'analysis_finished.json').exists()
    pair=next(r for r in read(ROOT/'paired_comparisons.json') if r['reference']==METHODS[1])
    cases=['static_4','fresh_500008_1','new3c_510006_0','unseen_400011_0']
    cases+=pair['gained'][:2]+pair['lost'][:2]
    contacts=[read(p)['case_id'] for p in sorted((ROOT/'formal'/METHODS[2]/'rows').glob('*.json')) if read(p)['geometric_contact']]
    cases+=contacts
    cases=list(dict.fromkeys(cases));evidence=[]
    for case in cases:
        for m in METHODS:
            row=read(ROOT/'formal'/m/'rows'/f'{case}_{m}.json');tr=trace(row['trace'])
            final=np.array(tr[-1]['state_after']);tail=tr[-50:]
            span=float(np.linalg.norm(final[:2]-np.array(tail[0]['state'][:2])))
            first=lambda predicate:next((compact(z) for z in tr if predicate(z)),None)
            held=first(lambda z:not z['timing']['planner_accepted'] and any(s['action'][0]>.05 for s in z['actuation_segments']))
            trailing=0
            for z in reversed(tr):
                if z['timing']['planner_accepted']:break
                trailing+=1
            held_tail=tr[-trailing:] if trailing else []
            stopped=0
            for z in reversed(tr):
                if z['state'][3]>1e-8 or z['state_after'][3]>1e-8:break
                stopped+=1
            e=dict(case_id=case,method=m,success=row['success'],collision_class=row['collision_class'],timeout=row['timeout'],
                static_geometric_contact=row['static_geometric_contact'],dense_min_static_gap=row['dense_min_static_gap'],
                dense_min_dynamic_gap=row.get('dense_min_dynamic_gap'),hidden_exists=row['hidden_exists'],
                final_time_s=row['sim_s'],final_speed=float(final[3]),final_goal_distance=row['final_goal_distance'],
                last_five_second_displacement_m=span,first_reveal_s=row['first_reveal_s'],
                trailing_no_new_plan_ticks=trailing,last_acceleration=tr[-1]['action'][0],
                trailing_over100_ticks=sum(z['timing']['complete_chain_ms']>100 for z in held_tail),
                trailing_unavailable_slot_ticks=sum(z.get('delay_decision_issued',False) and z.get('delay_reserved_slot_ms',0)>=100-1e-8 for z in held_tail),
                trailing_negative_static_recheck_ticks=sum(z.get('delay_recheck') is not None and z['delay_recheck']['static_margin']<0 for z in held_tail),
                final_stationary_duration_s=.1*stopped,
                first_positive_input_without_new_planner_acceptance=held,
                first_stale=first(lambda z:z['timing']['stale_rejected']),
                first_executor_miss=first(lambda z:z['timing']['executor_deadline_miss']),
                first_best_effort=first(lambda z:z['timing']['continuation_scope']=='best_effort_no_valid_backup'),
                first_feedback=first(lambda z:z['timing']['feedback_takeover']),
                scope_counts={k:sum(z['timing']['continuation_scope']==k for z in tr) for k in sorted({z['timing']['continuation_scope'] for z in tr})},
                terminal_reached=row['original_start_terminal_reached'],minimum_support_edges=row['minimum_support_edges'],
                trace=row['trace'],last_steps=[compact(z) for z in tr[-5:]])
            if row['timeout']:
                e['kinematic_timeout_pattern']='stationary_stagnation' if span<.3 and final[3]<.1 else 'moving_stagnation' if span<1.0 else 'unfinished_progress'
            evidence.append(e)
    output=dict(selection=dict(historical_cases=cases[:4],feedback_gains=pair['gained'][:2],feedback_losses=pair['lost'][:2],feedback_contact_cases=contacts),
        interpretation='Temporal associations and kinematic summaries, not a causal counterfactual proof. Positive held input alone can also occur during valid feedback.',cases=evidence)
    (ROOT/'case_evidence.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(cases=len(cases),method_case_pairs=len(evidence))))


if __name__=='__main__':main()
