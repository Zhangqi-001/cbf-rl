"""Replay completed development histories and inspect lawful branch sets.

These extra intervals are replay diagnostics, not independent test episodes.
All prefix/backup alternatives use the same currently observed support. Their
unexecuted trajectories are predictions and are never counted as simulations.
"""
from pathlib import Path

import numpy as np

from .common import read, save, csv_write, setup, load_base, features, sha
from .route_option_analysis import raw_trace
from .window_chain import WindowChainEnv, initialize, bank, composed, feedback, NAMES
from .exact_cache import install
from src.stage3e.execution import prediction, feedback as reference_feedback
from src.stage4b.evaluate import script_for


def main():
    setup(True)
    import torch
    torch.set_num_threads(1)
    install()
    cfg = read('configs/local_goal_v1.json')
    d = read('configs/local_window_chain_20261108_v2.json')
    out = Path('results/local_window_chain_20261108/replay_diagnosis_v1')
    out.mkdir(parents=True,exist_ok=False)
    base = load_base('cuda')
    jobs = [('key_v1','f2_511_target','original_feedback',[26,34,58,80,89]),
            ('key_v1','f2_511_target','switch_family_chain',[26,34,58,80,100]),
            ('key_v1','new4a_810005_1','switch_family_chain',[60,100,150,250])]
    fresh=Path('results/local_window_chain_20261108/fresh_v2')
    assert (fresh/'completed.json').exists()
    originals={r['case_id']:r for r in [read(p) for p in
        (fresh/'original_feedback/trace_frozen/rows').glob('*.json')]}
    candidates={r['case_id']:r for r in [read(p) for p in
        (fresh/'switch_family_chain/trace_frozen/rows').glob('*.json')]}
    lost=[name for name in sorted(originals) if originals[name]['success'] and not candidates[name]['success']]
    if lost:
        name=lost[0]
        for mode,row in [('original_feedback',originals[name]),('switch_family_chain',candidates[name])]:
            ticks=sorted(set(min(t,row['steps']-1) for t in [26,60,100,200,250]))
            jobs.append(('fresh_v2',name,mode,ticks))
    added=[name for name in sorted(originals) if not originals[name]['geometric_contact']
           and candidates[name]['geometric_contact']]
    if added:
        name=added[0]
        end=min(candidates[name]['steps']-1,68)
        contact_trace=raw_trace(candidates[name])
        last_chain=max(i for i,r in enumerate(contact_trace) if r['timing']['scheduled_chain_passed'])
        for mode,row in [('original_feedback',originals[name]),('switch_family_chain',candidates[name])]:
            ticks=sorted(set(min(t,end,row['steps']-1) for t in [20,last_chain,last_chain+1,40,50,60,68]))
            jobs.append(('fresh_v2',name,mode,ticks))
    rows, runs = [], []
    for run, case_id, mode, ticks in jobs:
        case = next(c for c in d['key_cases']+d['fresh_cases'] if c['id']==case_id)
        script,_ = script_for(cfg,case,'trace_frozen')
        source = Path('results/local_window_chain_20261108')/run/mode/'trace_frozen/rows'/f'{case_id}_frozen_sac.json'
        expected = raw_trace(read(source))
        env = None
        def callback(packet,planner):
            return base.predict(features(env,packet)[:72],deterministic=True)[0]
        WindowChainEnv.mechanism=mode
        WindowChainEnv.parameters=d['parameters']
        WindowChainEnv.parity_ticks=()
        env=WindowChainEnv(cfg,'frozen_sac',callback,script=script)
        options=dict(case_seed=case['seed'])
        if 'dynamic_seed' in case:
            options['dynamic_seed']=case['dynamic_seed']
        env.reset(options=options)
        error=0.
        while env.tick <= max(ticks):
            tick=int(env.tick)
            if tick in ticks:
                current=env.scheduled['control'].copy() if env.scheduled is not None else env.current.copy()
                initialize(env.safety,env.ego,env.belief,d['parameters'])
                lead=prediction(env.ego,[current],cfg)[-1]
                p,u=bank(env.safety,lead[None],current[None])
                p,u=p[:,0],u[:,0]
                h=d['parameters']['moving_prefix_ticks']
                pack=composed(env.safety,env.ego,current,env.belief,p[:h+1],u[:h])
                whole=np.concatenate([np.broadcast_to(env.ego,(1,len(NAMES),4)),p])
                margins=env.safety.adjusted(whole,tick)
                single=(margins.min(axis=(0,2))>=-1e-6)&(p[-1,:,3]==0.)&(u[-1,:,0]<=0.)
                reference=reference_feedback(env.safety,env.ego,current,env.belief)
                choices={}
                for mechanism in ['expanded_library','same_family_chain','switch_family_chain']:
                    value=feedback(env.safety,env.ego,current,env.belief,mechanism,d['parameters'])
                    choices[mechanism]=dict(control=value['control'].tolist(),scope=value['scope'],
                        first=value['chain']['selected_first'],suffix=value['chain']['selected_suffix'],
                        full_margin=value['full'],eligible_prefixes=value['chain']['eligible_prefixes'])
                pending=env.pending
                planner_pack=None
                planner_detail={}
                if pending is not None and pending['apply_tick']==tick+1:
                    predicted=prediction(env.ego,[current],cfg)[-1]
                    difference=predicted-pending['predicted_state']
                    difference[2]=(difference[2]+np.pi)%(2*np.pi)-np.pi
                    compatible=bool(np.max(abs(difference))<=cfg['stage3e_state_tolerance'] and
                        np.max(abs(current-pending['predicted_previous']))<1e-8)
                    planner_pack=composed(env.safety,env.ego,current,env.belief,
                        pending['path'][:h+1,None],pending['controls'][:h,None])
                    planner_detail=dict(pending_compatible=compatible,
                        pending_origin_tick=pending['observation_tick'],
                        pending_finite_suffixes=int(planner_pack['finite'].sum()),
                        pending_best_margin=float(planner_pack['full'].max()),
                        actual_saved_planner_accepted=expected[tick]['timing']['planner_accepted'])
                name=f'{case_id}_{mode}_{tick}'
                artifact=out/f'{name}.npz'
                additional={}
                if planner_pack is not None:
                    additional=dict(pending_whole=planner_pack['whole'],
                        pending_full=planner_pack['full'],pending_finite=planner_pack['finite'],
                        pending_controls=np.concatenate([
                            np.broadcast_to(current,(1,1,len(NAMES),2)),
                            np.broadcast_to(pending['controls'][:h,None,None],(h,1,len(NAMES),2)),
                            planner_pack['controls']]))
                np.savez_compressed(artifact,state=env.ego,current=current,active=env.belief.active,
                    names=np.array(NAMES),one_window_paths=whole,one_window_inputs=u,
                    one_window_margins=margins,composed_paths=pack['whole'],
                    composed_full_margins=pack['full'],composed_finite=pack['finite'],
                    suffix_controls=pack['controls'],**additional)
                rows.append(dict(case_id=case_id,history=mode,tick=tick,
                    detected_ever=bool(env.belief.detected_ever),support_edges=len(env.belief.active),
                    speed=float(env.ego[3]),original_finite=int(single[:7].sum()),
                    expanded_finite=int(single.sum()),diagonal_finite=int(np.diag(pack['finite']).sum()),
                    composed_finite_pairs=int(pack['finite'].sum()),
                    composed_finite_prefixes=int(pack['finite'].any(1).sum()),
                    prefixes_enabled_only_by_switch=[NAMES[i] for i in range(len(NAMES))
                        if pack['finite'][i].any() and not pack['finite'][i,i]],
                    reference_scope=reference['scope'],reference_control=reference['control'],
                    choices=choices,**planner_detail,
                    artifact=artifact.as_posix(),artifact_sha256=sha(artifact)))
            _,_,done,timeout,_=env.transition()
            actual=env.last_record
            saved=expected[tick]
            for field in ['state','state_after','physical_input']:
                error=max(error,float(np.max(abs(np.array(actual[field])-saved[field]))))
            assert error<1e-10,(case_id,mode,tick,error)
            if done or timeout: break
        runs.append(dict(case_id=case_id,history=mode,actual_replay_intervals=env.tick,
                         maximum_replay_error=error,probe_ticks=ticks,source_row_sha256=sha(source)))
        env.close()
    save(out/'states.json',rows)
    csv_write(out/'states.csv',rows)
    save(out/'completed.json',dict(replayed_histories=len(runs),runs=runs,
        actual_replay_intervals=sum(r['actual_replay_intervals'] for r in runs),
        lawful_branch_set_probes=len(rows),predicted_branches_are_not_executed_episodes=True,
        independent_test=False,new_model_updates=0))
    print(dict(probes=len(rows),runs=runs))


if __name__=='__main__':
    main()
