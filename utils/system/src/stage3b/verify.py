"""Check actual mask sampling, semantic slots and prediction/execution parity."""
import json
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from src.stage2b.motion import move_batch
from .env import PrimitiveEnv
from .safety import SLOTS


def main():
    torch.set_num_threads(1);cfg=json.loads(Path('configs/stage3b.json').read_text())
    env=PrimitiveEnv(cfg);obs,_=env.reset(options={'case_seed':1245})
    model=MaskablePPO('MlpPolicy',env,n_steps=8,batch_size=8,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),seed=194306,device='cpu')
    rng=np.random.default_rng(194306);steps=0;max_error=0.;invalid_masked=0;empty=0
    for seed in [1245,1229,1200,600001]:
        obs,_=env.reset(options={'case_seed':seed})
        for tick in range(80):
            mask=env.action_masks();physical=env.safety.slot_pack['valid'].copy();p=env.safety.pack
            assert mask.shape==(9,) and (np.array_equal(mask,physical) if physical.any() else mask.sum()==1 and mask[8])
            for _ in range(12):
                action,_=model.predict(obs,action_masks=mask,deterministic=False)
                assert mask[int(action)]
            # Changing evaluator-only truth without observing cannot affect a
            # current legal candidate/mask. No belief or sensor record changes.
            old_target=env.target.copy();old_hidden=env.hidden_exists;env.target+=100;env.hidden_exists=not old_hidden
            env.safety.prepare_view(env.ego,env.prev_u,env.belief,env.map)
            assert np.array_equal(physical,env.safety.slot_pack['valid'])
            env.target=old_target;env.hidden_exists=old_hidden
            action=int(rng.choice(np.flatnonzero(mask)));before=env.ego.copy()
            obs,_,term,trunc,info=env.step(action);record=env.last_info
            error=float(np.abs(move_batch(before,np.array(record['action']),cfg['dt'],cfg['vmax'])-env.ego).max())
            max_error=max(max_error,error,record['prediction_error']);steps+=1
            invalid_masked+=int(physical.any() and record['invalid_proposal']);empty+=int(not physical.any())
            assert not (record['proposed_valid'] and record['first_step_modified'])
            if term or trunc:break
    assert max_error<1e-7 and invalid_masked==0
    root=Path('results/stage3b_20261105');root.mkdir(exist_ok=True)
    result=dict(physical_steps=steps,max_prediction_execution_error=max_error,masked_invalid_with_options=invalid_masked,
        emergency_only_steps=empty,policy_samples_checked=steps*12,fixed_slots=SLOTS,observation_dim=156,
        truth_counterfactual_mask_unchanged=True,zero_invalid_action_reopening=True)
    (root/'interface_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
