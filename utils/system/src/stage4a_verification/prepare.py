"""Freeze assets and measured latency samples before any new evaluation."""
import csv
import gzip
import json
from pathlib import Path
import shutil
from .common import ROOT,OLD,CONFIG,METHODS,PROFILES,read,save,sha,checkpoint


def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(z) for z in stream]


def main():
    ROOT.mkdir(exist_ok=False)
    archive=Path('research/archives/stage4a_verification_start_20261106');archive.mkdir(exist_ok=False)
    for name in ['PI_REVIEW.md','PROJECT_STATUS.json']:shutil.copy2(Path('research')/name,archive/name)
    old_manifest=read(OLD/'delivery_final_members.json')
    save(ROOT/'previous_sha256.json',old_manifest)
    cfg=read('configs/stage4a.json')
    checkpoints={};sources={};audits=[]
    for method in METHODS:
        prov=read(OLD/'evaluation/formal'/method/'provenance.json')
        path=checkpoint(cfg,method)
        assert path.replace('\\','/')==prov['checkpoint'].replace('\\','/')
        digest=None if path=='nonlearning_reference' else sha(path)
        assert digest==prov['checkpoint_sha256']
        checkpoints[method]=dict(path=path,sha256=digest)
        sources[method]=prov['source_sha256']
    for module in ['env.py','planner.py','recovery.py','cache.py']:
        key='src/stage4a/'+module
        assert len({s[key] for s in sources.values()})==1,key
        assert next(iter(sources.values()))[key]==sha(key)
    with (OLD/'training_audit/episodes.csv').open(encoding='utf-8-sig',newline='') as stream:training=list(csv.DictReader(stream))
    with (OLD/'training_audit/collisions.csv').open(encoding='utf-8-sig',newline='') as stream:contacts=list(csv.DictReader(stream))
    summaries={r['variant']:r for r in read(OLD/'training_audit/aggregate.json')}
    initial=[]
    for method in METHODS[1:4]:
        folder=OLD/cfg['training_run_subdir']/method
        run=read(folder/'run.json');prov=read(folder/'provenance.json')
        progress=[json.loads(z) for z in (folder/'progress.jsonl').read_text().splitlines()]
        verification=read(folder/'replay_verification.json')
        assert run['physical_steps']==200000 and run['updates']==197952 and run['device']=='cuda'
        assert verification['all_requests_rewards_dones_matched'] and verification['synthetic_transitions']==0
        initial.append((prov['initial_actor_sha256'],prov['initial_critic_sha256']))
        group=[r for r in contacts if r['variant']==method and r['geometric_contact']=='True']
        identities=[(r['worker'],r['episode']) for r in group]
        assert len(set(identities))==len(group)==summaries[method]['contacts']
        audits.append(dict(method=method,run_sha256=sha(folder/'run.json'),checkpoint=checkpoints[method],
            physical_steps=run['physical_steps'],sac_updates=run['updates'],ended_episodes=run['episodes'],
            contacts=len(group),contacts_per_100k_steps=len(group)/run['physical_steps']*100000,
            contacts_per_100_ended_episodes=len(group)/run['episodes']*100,
            duplicate_contact_episode_ids=0,initial_actor_sha256=initial[-1][0],initial_critic_sha256=initial[-1][1],
            network=cfg['network'],observation_dimensions=72,progress_records=len(progress),
            reward_task='shared finite route potential, time/intervention/control variation/goal/contact/timeout',
            additional_reward='recovery and clipped execution correction' if method=='recovery_guided_sac' else 'clipped execution correction' if method=='intervention_only_sac' else 'none'))
    assert len(set(initial))==1
    new_seeds={c['seed'] for c in cfg['fresh_cases']};new_layouts={s//2 for s in new_seeds}
    actual_train_seeds={int(r['case_seed']) for r in training}
    declared=set(cfg['training_case_seeds'])
    assert not (new_seeds&actual_train_seeds or new_seeds&declared)
    assert not new_layouts&{s//2 for s in actual_train_seeds|declared}
    pairs=read(OLD/'paired_comparisons.json')
    fresh=next(p for p in pairs if p['split']=='fresh' and p['reference']=='frozen_sac' and p['method']=='recovery_guided_sac')
    save(ROOT/'asset_audit.json',dict(training=audits,total_physical_steps=sum(a['physical_steps'] for a in audits),
        total_sac_updates=sum(a['sac_updates'] for a in audits),checkpoints=checkpoints,
        common_safety_sources=True,new25_train_seed_overlap=[],new25_train_layout_overlap=[],
        fresh_gained=fresh['gained'],fresh_lost=fresh['lost'],
        new25_status='Previously reported Stage 4A cases reused for verification; not a final independent test set.',
        checkpoint_selection='The exact final 200000-step checkpoint used in Stage 4A, not outcome-selected.',
        reward_and_selection_evidence=['configs/stage4a.json','tools/stage4a_postrun.py','results/stage4a_20261106/heldout_frozen.json'],
        initial_condition_training=dict(yaw_uniform_range=cfg['train_pose_yaw_range'],speed_uniform_range=cfg['train_pose_speed_range']),
        original_summary_sha256=sha(OLD/'summary.csv'),source_hashes=sources))
    allcases=[dict(c,verification_split=split) for split in ['formal','fresh'] for c in cfg[split+'_cases']]
    oldrows=[]
    for case in allcases:
        for method in METHODS:oldrows.append(read(OLD/'evaluation'/case['verification_split']/method/'rows'/f'{case["id"]}_{method}.json'))
    mandatory=['f2_511_target','f2_620_target']+fresh['gained']+fresh['lost']
    mandatory+=sorted({r['case_id'] for r in oldrows if r['geometric_contact']})
    mandatory+= [r['case_id'] for r in sorted(oldrows,key=lambda r:r['no_valid_backup_steps']/r['steps'],reverse=True)[:5]]
    chosen=list(dict.fromkeys(mandatory))[:25]
    # Fill deterministically across the three scenario families and outcome classes.
    for success in [False,True]:
        for family in [0,1,2]:
            for c in allcases:
                if len(chosen)>=25:break
                if c['seed']//2%3==family and c['id'] not in chosen and any(r['case_id']==c['id'] and r['success']==success for r in oldrows):chosen.append(c['id'])
    assert len(chosen)==25
    verification=dict(base_config='configs/stage4a.json',base_config_sha256=sha('configs/stage4a.json'),
        cases=allcases,methods=METHODS,profiles=PROFILES,checkpoints=checkpoints,policy_updates=0,
        workers=4,wall_workers_max=4,threads_per_process=1,nice=15,affinity_total_cores=8,
        wall_case_ids=chosen,wall_selection='Original contact cases, all 4 fresh gains and 1 loss, high no-backup and deterministic outcome/family fill; before new results.',
        latency_index='Physical observation tick, not successful request count; absent requests do not shift the schedule.',
        latency_extension='Observed prefix preserved, then deterministic cyclic replay. Missing planner slots use the next observed launch sample, cyclically.',
        wall_mode='Full original-start episodes, 100ms-paced real asynchronous CPU planner; independent from common-delay tables.',
        diagnostic_anchors={'f2_511_target':60,'f2_620_target':100},diagnostic_ticks=20)
    save(CONFIG,verification)
    for profile,donor in PROFILES.items():
        for case in allcases:
            folder=OLD/'evaluation'/case['verification_split']/donor
            row=read(folder/'rows'/f'{case["id"]}_{donor}.json');tr=records(row['trace']);ticks=[]
            launches=[j for j,z in enumerate(tr) if z['timing']['planner_launched']];assert launches
            for tick in range(cfg['max_steps']):
                j=tick%len(tr);t=tr[j]['timing']
                planner_j=next((q for q in launches if q>=j),launches[0]);p=tr[planner_j]['timing']
                ticks.append(dict(tick=tick,source_tick=j,extended=tick>=len(tr),planner_source_tick=planner_j,
                    observation_ms=1000*(t['observation_ready_s']-t['observation_time_s']),
                    executor_ms=t['executor_ms'],recheck_ms=t.get('recheck_ms',0.),feedback_ms=t['feedback_compute_ms'],
                    planner_ms=p['planner_roundtrip_ms'],planner_compute_ms=p['planner_compute_ms'],ipc_ms=p['ipc_ms'],policy_ms=p['policy_ms']))
            save(ROOT/'latency_scripts'/profile/f'{case["id"]}.json',dict(profile=profile,case_id=case['id'],donor_method=donor,
                source_trace=row['trace'],source_sha256=sha(row['trace']),source_ticks=len(tr),
                extension=verification['latency_extension'],future_visible_to_policy=False,ticks=ticks))
    save(ROOT/'prepared.json',dict(cases=len(allcases),profiles=len(PROFILES),planned_controlled_episodes=len(allcases)*len(PROFILES)*len(METHODS),
        planned_wall_episodes=len(chosen)*len(METHODS),policy_updates=0,automatic_next_stage=False))
    print(json.dumps(read(ROOT/'prepared.json')))


if __name__=='__main__':main()
