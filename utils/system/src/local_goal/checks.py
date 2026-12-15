"""Verify completed physical ledgers against the SMDP intervals and checkpoints."""
import argparse
import gzip
import json
from pathlib import Path
import zipfile
from contextlib import ExitStack
import numpy as np
from .common import read,save,sha


def check_run(folder):
    root=Path(folder);run=read(root/'run.json');assert run['status']=='completed' and run['parameters_finite']
    max_reward_error=0.;max_action_error=0.;censored=0;intervals=0
    valid_actions=[];valid_rewards=[]
    # Formal ledgers are hundreds of MB compressed. Verify once in sequence,
    # retaining at most one interval instead of the complete physical history.
    with ExitStack() as stack:
        physical={int(p.stem.split('_')[1].split('.')[0]):stack.enter_context(gzip.open(p,'rt',encoding='utf-8'))
                  for p in sorted((root/'physical').glob('worker_*.jsonl.gz'))}
        last={i:0 for i in physical}
        ledger=stack.enter_context((root/'replay_identity.jsonl').open(encoding='utf-8'))
        for line in ledger:
            tr=json.loads(line);intervals+=1
            i=tr['worker'];begin=tr['physical_begin'];end=tr['physical_end']
            assert begin==last[i] and end-begin==tr['duration'],(i,begin,end,last[i])
            discounted=0.
            for j in range(tr['duration']):
                r=json.loads(next(physical[i]))
                assert r['worker_physical']==begin+j+1
                assert r['macro_origin_tick']==tr['origin_tick']
                discounted+=(.99**j)*r['reward']
                max_action_error=max(max_action_error,float(np.max(abs(np.asarray(r['macro_action'])-tr['a']))))
            max_reward_error=max(max_reward_error,abs(discounted-tr['reward']))
            last[i]=end
            if tr['censored']:censored+=tr['duration']
            else:valid_actions.append(tr['a']);valid_rewards.append(tr['reward'])
        assert sum(last.values())==run['physical_steps']
        assert all(not stream.readline() for stream in physical.values()),'Extra physical rows outside recorded intervals'
    assert max_reward_error<1e-9 and max_action_error<1e-9
    final=root/'checkpoints/final';state=read(final/'state.json');replay=np.load(final/'replay.npz')
    assert len(valid_actions)==len(replay['x'])==state['replay_rows']
    assert np.max(abs(replay['a']-np.asarray(valid_actions)))<1e-7
    assert np.max(abs(replay['reward'].ravel()-np.asarray(valid_rewards)))<1e-5
    with zipfile.ZipFile(final/'model.zip') as archive:
        names=archive.namelist()
        assert all(n in names for n in ['actor.optimizer.pth','critic.optimizer.pth','ent_coef_optimizer.pth'])
    assert state['model_sha256']==sha(final/'model.zip') and state['replay_sha256']==sha(final/'replay.npz')
    result=dict(passed=True,physical_steps=run['physical_steps'],updates=run['updates'],
        intervals=intervals,replay_rows=len(valid_actions),censored_physical_steps=censored,
        maximum_discounted_reward_error=max_reward_error,maximum_macro_action_error=float(max_action_error),
        physical_rows_contiguous=True,no_duplicate_or_missing_intervals=True,
        optimizer_states_in_model=True,replay_and_model_hashes_verified=True,streamed_physical_ledger=True)
    save(root/'execution_check.json',result);print(result,flush=True);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    check_run(parser.parse_args().run)
