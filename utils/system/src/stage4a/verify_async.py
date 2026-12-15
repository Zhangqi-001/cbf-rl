"""Verify asynchronous replay identities against actual same-worker records."""
import argparse,gzip,json,pickle
from pathlib import Path
import numpy as np
from .train import digest


def verify(folder):
    folder=Path(folder);run=json.loads((folder/'run.json').read_text())
    receipt=json.loads((folder/'final_receipt.json').read_text())
    assert digest(folder/'final_model.zip')==receipt['model_sha256']
    assert digest(folder/'final_replay.pkl')==receipt['replay_sha256']
    with (folder/'final_replay.pkl').open('rb') as stream:buffer=pickle.load(stream)
    ledger=[json.loads(z) for z in (folder/'replay_identity.jsonl').read_text().splitlines()]
    count=run['physical_steps'];assert len(ledger)==count==buffer.size()
    assert [r['physical_index'] for r in ledger]==list(range(1,count+1))
    identities={(r['worker'],r['episode'],r['tick']):r for r in ledger}
    assert len(identities)==count
    seen=0;continuity=0
    for file in sorted((folder/'transitions').glob('*.jsonl.gz')):
        previous=None
        with gzip.open(file,'rt',encoding='utf-8') as stream:
            for tick,line in enumerate(stream,1):
                record=json.loads(line)
                row=identities[(record['worker_id'],record['episode_number'],tick)]
                index=row['replay_index'];assert row['case_seed']==record['case_seed']
                assert np.allclose(buffer.actions[index,0],record['request'],rtol=0,atol=1e-7)
                assert np.isclose(buffer.rewards[index,0],record['reward'],rtol=1e-6,atol=1e-6)
                assert bool(buffer.dones[index,0])==any(record[k] for k in ['success','collision','timeout'])
                if previous is not None:
                    prev_row,prev_record=previous
                    assert np.array_equal(buffer.next_observations[prev_row['replay_index'],0],buffer.observations[index,0])
                    assert np.array_equal(prev_record['state_after'],record['state'])
                    continuity+=1
                previous=(row,record);seen+=1
    assert seen==count
    data=dict(physical_steps=count,replay_transitions=buffer.size(),identities_unique=True,
        all_requests_rewards_dones_matched=True,same_episode_observation_state_links=continuity,
        model_replay_hashes_verified=True,synthetic_transitions=0)
    (folder/'replay_verification.json').write_text(json.dumps(data,indent=2));print(json.dumps(data),flush=True)
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();verify(a.run)
