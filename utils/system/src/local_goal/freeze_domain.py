"""Strengthen declared map variation before any independent evaluations."""
from datetime import datetime,timezone
from .common import ROOT,CONFIG,read,save,sha
from .scenes import geometry_sha


def main():
    assert not (ROOT/'evaluation/independent').exists(),'Independent outcomes already exist; do not redefine the test'
    cfg=read(CONFIG)
    train=[22_100_000+i for i in range(180)]
    cfg['training_case_seeds'] += [2*m+p for m in train for p in [0,1]]
    cfg['geometry_branch_data_maps']=train
    layouts=[32_100_000+i for i in range(300) if (32_100_000+i)%3!=0][:200]
    identity={m:geometry_sha(m%3,m) for m in layouts}
    assert len(set(identity.values()))==200
    cases=[]
    for layout in layouts:
        for dynamic_id in range(4):
            cases.append(dict(id=f'local_v2_{layout}_{dynamic_id}',layout=layout,
                seed=2*layout+int(dynamic_id>0),dynamic_seed=layout*17+dynamic_id,
                target_present=dynamic_id>0,map_group=layout,family=layout%3,
                geometry_sha256=identity[layout],verification_split='local_goal_independent'))
    freeze=ROOT/'independent_freeze_v2.json'
    assert not freeze.exists()
    save(freeze,dict(created_at=datetime.now(timezone.utc).isoformat(),maps=200,dynamic_instances=600,
        absent_pair_instances=200,total_instances=800,instances=cases,
        scene_source_sha256=sha('src/local_goal/scenes.py'),
        geometry='independent polygon shape, rotation, scale and 1-3 extra convex obstacles; not just common translation',
        supersedes='unexecuted v1 translation-only test definition; original retained',
        independent_unit='map group; target trajectories and delay profiles nested within map',
        delay_profiles=['trace_frozen','trace_intervention'],selection_use=False))
    cfg.update(independent_freeze_path=freeze.as_posix(),independent_freeze_sha256=sha(freeze),
        scene_source_sha256=sha('src/local_goal/scenes.py'))
    save(CONFIG,cfg)
    print(dict(maps=200,dynamic_instances=600,unique_geometry_hashes=len(set(identity.values())),independent_runs=0))


if __name__=='__main__':main()
