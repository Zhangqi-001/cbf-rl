"""Verify spatial alternatives with rate-limited pursuit and the original plant."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.paired_occlusion.evaluate import OUT
from benchmarks.paired_occlusion.scenes import ROOT, installed, case
from src.branch_recovery.common import config, read, save
from src.branch_recovery.env import RecoveryLearningEnv
from src.unstructured_v1.env import OcclusionEnv


def run(ident):
    with installed() as reg:
        row = reg[ident]
        env = RecoveryLearningEnv(dict(config(), _scene_initialized=True), split="validation")
        env.reset(options=case(row, 0, 100))
        x, y = row["conflict"]
        start = row["start"][0]
        if row["family"] == "two_channels":
            controls = [(start, 0), (start+.95, .28), (start+1.5, .95), (start+1.7, 1.85),
                        (start+1.7, 3.2), (start+2.05, 4.25), (start+2.8, 4.95),
                        (start+3.8, 5.25), (x, 5.25), (x+1.4, 4.85), (x+2.5, 3.5),
                        (x+3.9, 1.4), (x+5.2,.35), (x+6.5,0), (20,0)]
        else:
            offsets = np.linspace(-3.5, 3.5, 41)
            half_width = x - row["polygons"][1][1][0]
            amplitude = .50 if half_width < 1.8 else .69
            controls = [(start, 0), *((x+d, amplitude*(1+np.cos(np.pi*d/3.5))) for d in offsets), (20, 0)]
        points = np.array(controls)
        points[:, 1] = y+row["side"]*points[:, 1]
        arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0),axis=1).cumsum()]
        samples = np.arange(0, arc[-1], .05)
        guide = np.column_stack([np.interp(samples, arc, p) for p in points.T])
        trace = []
        previous = np.zeros(2)
        hold_tick = None
        rate = np.array([env.cfg["a_rate"], env.cfg["k_rate"]])*env.cfg["dt"]
        while True:
            i = np.linalg.norm(guide-env.ego[:2], axis=1).argmin()
            delta = guide[min(i+15,len(guide)-1)]-env.ego[:2]
            angle = np.arctan2(delta[1],delta[0])-env.ego[2]
            speed = 1.15
            if row["family"] == "passing_bay":
                if hold_tick is None and env.ego[0] >= x-.65:
                    hold_tick = env.tick
                if hold_tick is not None and env.tick-hold_tick < 32:
                    speed = 0.
            desired = np.clip([1.8*(speed-env.ego[3]),2*np.sin(angle)/max(.1,np.linalg.norm(delta))],
                              [env.cfg["amin"],-env.cfg["kmax"]],[env.cfg["amax"],env.cfg["kmax"]])
            u = np.clip(desired,previous-rate,previous+rate) if env.tick else np.zeros(2)
            previous = u
            env.safety.solve = lambda *_: (u, dict(backup_used=False, backup_failure=False, intervention=0.))
            _, _, term, trunc, info = OcclusionEnv.step(env, np.zeros(2))
            trace.append(env.ego[:2].tolist())
            if term or trunc:
                return dict(layout=ident, family=row["family"], goal=bool(info["goal"]),
                            contact=bool(info["collision"]), time_s=info["travel_time"], xy=trace)


if __name__ == "__main__":
    rows = read(ROOT/"layouts.json")["layouts"]
    with ProcessPoolExecutor(4) as pool:
        save(OUT/"spatial_probes.json", list(pool.map(run, [r["id"] for r in rows if r["family"]!="blind_crossing"])))
