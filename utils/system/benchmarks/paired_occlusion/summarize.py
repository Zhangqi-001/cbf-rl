"""Reduce raw episodes and plot actual geometry, probe locations and target motion."""
from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from benchmarks.paired_occlusion.evaluate import METHODS, OUT
from benchmarks.paired_occlusion.probe import DECISION
from benchmarks.paired_occlusion.scenes import BRANCHES, ROOT, nodes
from src.branch_recovery.common import read, save, config
from src.unstructured_v1.geometry import Map


def first_difference(left, right):
    return next((i for i,(a,b) in enumerate(zip(left,right))
                 if not np.allclose(a,b,rtol=0,atol=1e-6)), None)


def summarize():
    rows = [read(f) for f in sorted((OUT/"episodes").glob("*.json"))]
    by_key = {(r["layout"], r["branch"], r["delay"], r["method"]):r for r in rows}
    assert len(rows)==len(by_key)==108
    results, pairs = [], []
    for (method, delay), group in groupby(sorted(rows,key=lambda r:(r["method"],r["delay"])),
                                          key=lambda r:(r["method"],r["delay"])):
        group = list(group)
        assert all(sum(r[k] for k in ("goal","contact","timeout"))==1 for r in group)
        results.append(dict(method=method, delay=delay, n=len(group),
                            **{k:sum(r[k] for r in group) for k in ("goal","contact","timeout","missed")},
                            success_by_branch={b:sum(r["goal"] for r in group if r["branch"]==b) for b in BRANCHES}))
        for layout in sorted({r["layout"] for r in group}):
            a,b = [by_key[layout,branch,delay,method] for branch in BRANCHES[1:]]
            action_diff = first_difference(a["controls"],b["controls"])
            requests = {tick:(digest, u) for tick,digest,u in a["requests"]}
            first_input = next((t for t,h,_ in b["requests"] if t in requests and h!=requests[t][0]),None)
            other = {tick:u for tick,_,u in b["requests"]}
            stop = min(len(a["controls"]),len(b["controls"]))
            first_request = next((t for t in sorted(requests.keys() | other.keys()) if t < stop
                                  and (t not in requests or t not in other or
                                       first_difference([other[t]],[requests[t][1]]) is not None)),None)
            pairs.append(dict(method=method,delay=delay,layout=layout,first_different_input_at_common_request=first_input,
                              first_different_request_or_schedule=first_request,first_different_applied_tick=action_diff))
    probes = read(OUT/"physical_probes.json")
    assert len(probes)==36
    times, always_wait = [], []
    for row in probes:
        for branch in BRANCHES:
            d = row[branch]
            assert d["go"]["legal_yield"] is not None
            selected = d["wait"] if d["go"]["legal_yield"] else d["go"]
            assert selected["goal"]
            times.append(selected["time_s"])
            always_wait.append(d["wait"]["time_s"])
    save(OUT/"summary.json",dict(closed_loop=results,paired_controls=pairs,
                                 legal_rule_witness_mean_s=np.mean(times),always_wait_mean_s=np.mean(always_wait),
                                 active_only_by_decision=sum(r["first_stationary_difference"]["depart_return"] is None
                                     and r["first_legal_difference"]["depart_return"] is not None for r in probes)))


def figure():
    manifest = read(ROOT/"layouts.json")["layouts"]
    probes = {r["layout"]:r for r in read(OUT/"physical_probes.json")}
    spatial = {r["layout"]:r for r in read(OUT/"spatial_probes.json")}
    cfg = config()
    plt.rcParams.update({"font.size":9, "pdf.fonttype":42})
    fig, axes = plt.subplots(2,3,figsize=(11.5,6.1),gridspec_kw={"height_ratios":[1.5,1]})
    for col, (i, title) in enumerate(zip((0,15,24),("Blind junction","Narrow passage with bay","Two channels"))):
        row = manifest[i]
        data = probes[row["id"]]
        ax = axes[0,col]
        mapping = Map(row["polygons"],cfg["world"])
        gx,gy=np.meshgrid(np.linspace(0,22,221),np.linspace(0,16,161))
        points=np.c_[gx.ravel(),gy.ravel()]
        state=np.array(data["depart"]["go"]["decision_state"])
        seen=mapping.visible(state[:2],points,cfg["sensor_range"]).reshape(gx.shape)
        ax.imshow(seen,extent=[0,22,0,16],origin="lower",cmap=ListedColormap(["#ffffff","#d5eae9"]),
                  vmin=0,vmax=1,interpolation="nearest")
        for poly in row["polygons"]:
            ax.fill(*np.array(poly).T,color="#525d68")
        ax.plot([row["start"][0],row["goal"][0]],[row["start"][1],row["goal"][1]],":",color="#637686")
        if row["id"] in spatial:
            ax.plot(*np.array(spatial[row["id"]]["xy"]).T,"--",color="#8a5595",lw=1.5)
        ax.plot(*state[:2],"o",color="#0072b2",ms=5)
        ax.plot(*row["start"][:2],">",color="#202020")
        ax.plot(*row["goal"],"*",color="#202020",ms=9)
        ax.plot(*np.array(nodes(row,2)[:14]).T,color="#c45b18",lw=2)
        ax.set(xlim=(0,22),ylim=(0,16),title=title,xlabel="x (m)",ylabel="y (m)" if col==0 else "")
        ax=axes[1,col]
        t = np.arange(16)*cfg["dt"]*cfg["target_period_steps"]
        for b,color,style in [(1,"#0072b2","--"),(2,"#c45b18","-")]:
            path=nodes(row,b)[:16]
            ax.plot(t,np.abs(path[:,1]-row["conflict"][1]),style,color=color,lw=2)
        ax.axvline(DECISION*cfg["dt"],color="#303030",lw=1,ls=":")
        ax.set(xlabel="Time (s)",ylabel="Offset from crossing (m)" if col==0 else "",
               xlim=(0,15),ylim=(-.2,3.6))
    fig.legend(handles=[Patch(color="#d5eae9",label="Visible from probe"),Line2D([],[],marker="o",ls="",color="#0072b2",label="Probe at 4.8 s"),
                        Line2D([],[],ls="--",color="#8a5595",label="Alternate vehicle path"),
                        Line2D([],[],ls="--",color="#0072b2",label="Depart"),
                        Line2D([],[],color="#c45b18",label="Return")],
               loc="lower center",ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"paired_scenes.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    summarize()
    figure()
