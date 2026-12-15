"""Frozen-policy common-clock evaluations; independent maps are never fitted."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .common import ROOT, CONFIG, setup, read, save, sha, features, load_base, csv_write
from .env import LocalEnv
from .layers import LayerEnv, LAYERS
from src.stage4b.evaluate import script_for
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics


def episode(case, method, checkpoint, profile, output, cfg, policy_spec=None, exact_cache=False, record_features=False):
    setup(True)
    if exact_cache:
        from .exact_cache import install
        install()
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1); torch.cuda.set_per_process_memory_fraction(.1)
    base = load_base('cuda') if method != 'nonlearning_reference' else None
    value_model=None
    if policy_spec and policy_spec.get('kind')=='recourse':
        from .value import load_value
        value_model=load_value(checkpoint,'cuda',require_gate=not policy_spec.get('allow_ungated_research',False));model=None
        if policy_spec.get('score_version'):value_model.score_version=policy_spec['score_version']
    else:
        custom = None
        if policy_spec and policy_spec.get('observation_dim'):
            # Historical NumPy-2 checkpoints contain incompatible space RNGs.
            # Replace only the declared bounds; deterministic weights are kept.
            from gymnasium.spaces import Box
            custom = dict(observation_space=Box(-1, 1, (policy_spec['observation_dim'],), np.float32),
                action_space=Box(-1, 1, (2,), np.float32))
        model = (SAC.load(checkpoint, device='cuda', custom_objects=custom)
            if checkpoint and not (policy_spec and policy_spec['kind']=='constant') else None)
    if policy_spec:
        if 'physical_steps' in policy_spec: assert model.num_timesteps==policy_spec['physical_steps']
        if 'seed' in policy_spec: assert model.seed==policy_spec['seed']
    env = None; residual = np.zeros(2); until = -1; inference = []; policy_inputs = []
    if policy_spec and policy_spec['kind']=='constant':
        residual=np.asarray(policy_spec['residual'],dtype=np.float32)
        assert residual.shape==(2,) and np.abs(residual).max()<=1

    def callback(packet, planner):
        nonlocal residual, until
        started = time.perf_counter()
        x = features(env, packet)
        if method == 'nonlearning_reference':
            from src.stage3e.execution import prediction
            state = prediction(packet['state'], packet['prefix'], cfg)[-1]
            # Reuse the static-map route controller; no future sensor or truth.
            physical = env.navigator.actions(state[None, :], np.array([1.6]))[0]
            speed = np.clip(state[3]+physical[0]/1.8, 0, cfg['vmax'])
            action = np.array([2*speed/cfg['vmax']-1, physical[1]/cfg['kmax']])
        else:
            if value_model is not None and packet['tick'] >= until:
                if policy_spec.get('candidate_descriptors'):
                    descriptors=np.asarray(policy_spec['candidate_descriptors'],float).copy()
                    descriptors[:,2]/=12.
                else:descriptors=np.asarray(value_model.candidate_descriptors,float)
                assert descriptors.ndim==2 and descriptors.shape[1]==3
                candidate_ids=np.flatnonzero((np.abs(descriptors[:,2]-1.)<1e-7)&
                    ((np.abs(descriptors[:,:2]).sum(1)>1e-8)| (np.arange(len(descriptors))==0)))
                candidate_actions=np.clip(2*descriptors[candidate_ids,:2],-1,1).astype(np.float32)
                xx=torch.as_tensor(np.repeat(x[None,:],len(candidate_ids),axis=0),device='cuda')
                aa=torch.as_tensor(candidate_actions,device='cuda')
                scores=value_model.score(xx,aa)
                residual=candidate_actions[int(torch.argmax(scores).item())]
                until=packet['tick']+12
                action=np.clip(base.predict(x[:72],deterministic=True)[0]+.5*residual,-1,1)
            elif model is not None and policy_spec and policy_spec['kind']=='direct':
                assert model.observation_space.shape[0] in [72,96]
                action = model.predict(x[:model.observation_space.shape[0]],deterministic=True)[0]
            elif model is not None and packet['tick'] >= until:
                residual = model.predict(x, deterministic=True)[0]; until = packet['tick']+12
                action = np.clip(base.predict(x[:72], deterministic=True)[0]+.5*residual, -1, 1)
            else:
                action = np.clip(base.predict(x[:72], deterministic=True)[0]+.5*residual, -1, 1)
        inference.append(1000*(time.perf_counter()-started))
        if record_features:
            policy_inputs.append((int(packet['tick']),x.copy(),np.array(action,copy=True)))
        return action

    script, script_path = script_for(cfg, case, profile)
    cls = LayerEnv if method in LAYERS else LocalEnv
    env = cls(cfg, method, callback, script=script)
    options = dict(case_seed=case['seed'])
    if 'dynamic_seed' in case: options['dynamic_seed'] = case['dynamic_seed']
    rows = []; began = time.perf_counter()
    try:
        initial, _ = env.reset(options=options)
        if 'target_present' in case: assert env.hidden_exists == case['target_present']
        while True:
            available_nominal = env.nominal.copy()
            _, _, terminated, truncated, _ = env.transition()
            env.last_record['last_accepted_nominal_before_interval'] = available_nominal.tolist()
            rows.append(env.last_record)
            if terminated or truncated: break
        folder = Path(output)
        row = finish_row(env, case, method, rows, folder, initial, time.perf_counter()-began)
        row.update(extra_metrics(rows, cfg), profile=profile,
            map_group=case.get('map_group', case['seed']//2), family=case['seed']//2 % 3,
            dynamic_seed=case.get('dynamic_seed'), target_present=env.hidden_exists,
            geometry_sha256=case.get('geometry_sha256'),
            verification_split=case.get('verification_split','development'),
            checkpoint=checkpoint or (cfg['stage3c_checkpoint'] if base else None),
            checkpoint_sha256=sha(checkpoint or cfg['stage3c_checkpoint']) if base else None,
            latency_script=script_path.as_posix(), latency_sha256=sha(script_path), policy_updates=0,
            policy_device='local_cuda' if base else 'nonlearning_cpu',
            value_gate_passed=(bool(torch.load(checkpoint,map_location='cpu',weights_only=False)['decision_value_supported'])
                               if value_model is not None else None),
            research_only_ungated=bool(policy_spec.get('allow_ungated_research',False)) if value_model is not None else False,
            frozen_base_training_condition='Stage3A SAC trained with common recovery filter' if base else None,
            layer_comparison_scope=('fixed learned policy on common clock' if model else
                                    'fixed-weight execution-layer comparison; no new layer-specific policy training'),
            learned_policy_kind=policy_spec['kind'] if policy_spec else 'residual' if model else None,
            checkpoint_physical_steps=int(model.num_timesteps) if model else None,
            checkpoint_training_seed=model.seed if model else None,
            mean_policy_ms=float(np.mean(inference)), p95_policy_ms=float(np.percentile(inference,95)),
            p99_policy_ms=float(np.percentile(inference,99)),
            safety_layer=method if method in LAYERS else 'stage3e_feedback_backup',
            no_backup_metric_applicable=method!='sac_no_safety',
            intervention_energy=float(sum(np.linalg.norm((np.asarray(z['physical_input'])-
                z['applied_meta'].get('nominal',z['physical_input']))/[3.5,1.3])**2*cfg['dt'] for z in rows)),
            accepted_reference_intervention_energy=float(sum(np.linalg.norm((np.asarray(z['physical_input'])-
                z['last_accepted_nominal_before_interval'])/[3.5,1.3])**2*cfg['dt'] for z in rows)),
            intervention_metric_note='original metric omits feedback without nominal metadata; accepted-reference metric includes every physical interval and may use an aged request',
            actual_dynamics_ms=None, persistent_certificate_claimed=False,exact_cache=exact_cache)
        save(folder/'rows'/f'{case["id"]}_{method}.json', row)
        if record_features:
            target=folder/'policy_inputs'/f'{case["id"]}_{method}.npz'
            target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,ticks=[p[0] for p in policy_inputs],
                x=np.array([p[1] for p in policy_inputs]),action=np.array([p[2] for p in policy_inputs]))
        return row
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['key','development','independent'], default='key')
    p.add_argument('--methods', nargs='*', default=['frozen_sac','nonlearning_reference',*LAYERS])
    p.add_argument('--residual-checkpoint'); p.add_argument('--residual-method', default='outcome_residual')
    p.add_argument('--policies',help='JSON mapping method names to frozen checkpoint, kind, seed and physical_steps')
    p.add_argument('--workers', type=int, default=4); p.add_argument('--output', required=True)
    p.add_argument('--cpu-offset',type=int); p.add_argument('--cpu-count',type=int)
    p.add_argument('--map-shard',type=int,default=0); p.add_argument('--map-shards',type=int,default=1)
    p.add_argument('--exact-cache',action='store_true')
    p.add_argument('--record-features',action='store_true',help='Save lawful policy inputs for development diagnostics')
    p.add_argument('--reuse-completed',help='Inherit immutable completed rows from a compatible interrupted evaluation')
    p.add_argument('--cases', nargs='+'); p.add_argument('--profiles', nargs='+', default=['trace_frozen','trace_intervention'])
    args = p.parse_args(); setup(True); cfg = read(CONFIG)
    if args.cpu_offset is not None or args.cpu_count is not None:
        import psutil
        assert args.cpu_offset is not None and args.cpu_count is not None
        affinity=list(range(args.cpu_offset,args.cpu_offset+args.cpu_count))
        assert affinity and affinity[0]>=0 and affinity[-1]<psutil.cpu_count()
        psutil.Process().cpu_affinity(affinity)
    assert 0 <= args.map_shard < args.map_shards
    if args.split == 'independent':
        assert sha(cfg['independent_freeze_path']) == cfg['independent_freeze_sha256']
        cases = read(cfg['independent_freeze_path'])['instances']
        assert args.residual_checkpoint or args.policies, 'Freeze the candidate policy before running the independent grid'
    else:
        cases = cfg['development_cases']
        if args.split == 'key': cases = [c for c in cases if c.get('layout') in [511,620,810005,810011] and c['seed']%2]
    if args.cases: cases = [c for c in cases if c['id'] in args.cases]
    if args.map_shards > 1:
        groups=sorted({c.get('map_group',c['seed']//2) for c in cases})
        selected={g for i,g in enumerate(groups) if i%args.map_shards==args.map_shard}
        cases=[c for c in cases if c.get('map_group',c['seed']//2) in selected]
    assert cases
    cases = [dict(c, split=args.split) for c in cases]
    methods = list(args.methods)
    assert set(methods)<=set(LAYERS+['frozen_sac','nonlearning_reference']), 'Unknown fixed-policy method'
    policies = read(args.policies) if args.policies else {}
    assert all(s.get('kind') in ['residual','direct','recourse','constant'] and Path(s['checkpoint']).exists() for s in policies.values())
    methods += list(policies)
    if args.residual_checkpoint: methods.append(args.residual_method)
    assert len(set(methods)) == len(methods)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    definition = dict(split=args.split, cases=cases, methods=methods, profiles=args.profiles,
                      residual_checkpoint=args.residual_checkpoint,
                      checkpoint_sha256=sha(args.residual_checkpoint) if args.residual_checkpoint else None,
                      config_sha256=sha(CONFIG), policy_updates=0)
    if args.exact_cache:definition['exact_cache']=True
    if args.record_features:definition['record_features']=True
    if args.map_shards > 1:definition['map_shard']=dict(index=args.map_shard,count=args.map_shards)
    if args.reuse_completed:definition['reused_run']=Path(args.reuse_completed).as_posix()
    if policies:
        definition['learned_policies']={m:dict(s,sha256=sha(s['checkpoint'])) for m,s in policies.items()}
        definition['policy_manifest_sha256']=sha(args.policies)
    if (output/'definition.json').exists(): assert read(output/'definition.json') == definition
    else:
        save(output/'definition.json', definition)
        save(output/'config.json',cfg)
        sources=[p for module in ['local_goal','stage2','stage2b','stage3a','stage3b','stage3c','stage3d','stage3e','stage4a','stage4b','stage4a_verification']
                 for p in (Path('src')/module).glob('*.py')]
        for file in sources:
            dest=output/'source'/file;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dest)
        save(output/'source_sha256.json',{p.as_posix():sha(p) for p in sources})
    inherited=[]
    if args.reuse_completed:
        prior=Path(args.reuse_completed);previous=read(prior/'definition.json')
        for key in ['split','cases','methods','profiles','residual_checkpoint','checkpoint_sha256','config_sha256','policy_updates']:
            assert definition[key]==previous[key],f'Incompatible inherited evaluation: {key}'
        assert definition.get('learned_policies')==previous.get('learned_policies')
        assert not args.record_features,'Reevaluate when per-dispatch features are required'
        for file in sorted(prior.glob('*/rows/*.json')):
            try:row=read(file)
            except (ValueError,OSError):continue # preserve any interrupted partial file
            assert Path(row['trace']).exists(),file
            target=output/file.relative_to(prior);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==sha(file)
            else:shutil.copy2(file,target)
            inherited.append(dict(source=file.as_posix(),destination=target.as_posix(),sha256=sha(file),
                trace=row['trace'],original_runtime_retained=True))
        save(output/'inherited_rows.json',inherited)
    pending = []
    for profile in args.profiles:
        folder = output/profile
        for sub in ['rows','traces','events']: (folder/sub).mkdir(parents=True,exist_ok=True)
        for case in cases:
            for method in methods:
                spec = policies.get(method)
                cp = spec['checkpoint'] if spec else args.residual_checkpoint if method==args.residual_method else None
                target = folder/'rows'/f'{case["id"]}_{method}.json'
                if not target.exists(): pending.append((case,method,cp,profile,str(folder),cfg,spec,args.exact_cache,args.record_features))
                else:
                    expected = sha(cp or cfg['stage3c_checkpoint']) if method!='nonlearning_reference' else None
                    assert read(target)['checkpoint_sha256'] == expected
    completed = len(cases)*len(methods)*len(args.profiles)-len(pending)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(episode,*task) for task in pending]):
            row = future.result(); completed += 1
            print(json.dumps({k:row[k] for k in ['case_id','method','profile','success','geometric_contact','steps']}),flush=True)
            save(output/'status.json',dict(completed=completed,expected=len(cases)*len(methods)*len(args.profiles)))
    rows = [read(path) for path in sorted(output.glob('*/rows/*.json'))]
    csv_write(output/'summary.csv',rows)
    save(output/'completed.json',dict(episodes=len(rows),newly_evaluated_episodes=len(rows)-len(inherited),
                                    inherited_episodes=len(inherited),independent=args.split=='independent',policy_updates=0,
                                    complete_grid=len(rows)==len(cases)*len(methods)*len(args.profiles)))


if __name__ == '__main__': main()
