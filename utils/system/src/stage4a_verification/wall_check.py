"""One smoke episode after correcting an observation deadline double count."""
from .common import ROOT,CONFIG,read,save,runtime_setup
from .evaluate import wall_episode
from .verify import folder


def main():
    runtime_setup();case=next(c for c in read(CONFIG)['cases'] if c['id']=='f2_511_target')
    output=folder(ROOT/'wall_observation_fix_smoke')
    row=wall_episode(case,'frozen_sac',output)
    assert row['physical_rate_violations']==row['truth_exclusions']==0 and row['steps']>0
    save(output/'row.json',row)
    save(output/'checks.json',dict(passed=True,scope='actual wall interface smoke only',
        observation_delay_charged_once=True,policy_updates=0,formal_episodes=False))
    print(dict(wall_observation_fix_smoke=True,steps=row['steps'],wall_s=row['wall_s']),flush=True)


if __name__=='__main__':main()
