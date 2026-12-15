"""Train Topology-Reachability Anticipatory Actor-Critic via PPO on the 180 training layouts (GPU, Round 2).

Strictly uses ONLY the `train` split (180 layouts x 4 branches = 720 tasks):
- 156 train layouts for online PPO + warm-start curriculum bank (covering all 32 non-val two_channels island layouts)
- 24 fixed held-out `train_val` layouts (96 episodes, strictly inside `train`) for deterministic checkpoint selection.
Never touches the 36 `development` layouts or 60 sealed `test` layouts.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize numerical libraries before torch on Windows.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.research_v2.scenes import load_split
from src.branch_recovery.anticipatory_policy import (
    AnticipatoryActorCritic,
    PPOConfig,
    compute_gae,
    ppo_update,
    save_checkpoint,
)
from src.branch_recovery.anticipatory_rl import (
    AnticipatoryEnv,
    AnticipatoryReplayFilter,
    AnticipatoryWallFilter,
)
from src.branch_recovery.anticipatory_skills import ACTION_NAMES, N_ACTIONS
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.common import read, save
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont


_W_SETTINGS = None
_W_LEGACY = None
_W_MODEL = None


def _worker_init(split_name: str):
    global _W_SETTINGS, _W_LEGACY
    _W_SETTINGS = read(cont.CONFIG)
    _W_LEGACY = read(progress.CONFIG)
    with patch.multiple(
        stage,
        EACREnv=AnticipatoryEnv,
        ProtectedReplayFilter=AnticipatoryReplayFilter,
        ProtectedWallFilter=AnticipatoryWallFilter,
    ):
        stage.initialize(split_name, "fixed", stage.CONFIG, False, protect_window=True)
    stage.EX.env.cfg["trace_safety_evidence"] = False


def _episode_reward(env, res: dict, start_xy: np.ndarray) -> float:
    goal = bool(res.get("goal", False))
    contact = bool(res.get("contact", False))
    seconds = float(res.get("seconds", 35.0))
    if contact:
        return -2.0
    if goal:
        return 1.0 + 0.15 * max(0.0, (35.0 - seconds) / 35.0)
    portal = getattr(env.safety, "island", None) or getattr(env.safety, "portal", None)
    if portal is not None:
        start_s = float(start_xy @ portal.direction)
        end_s = float(env.ego[:2] @ portal.direction)
        goal_s = float(env.goal @ portal.direction)
    else:
        start_s = float(start_xy[0])
        end_s = float(env.ego[0])
        goal_s = float(env.goal[0])
    prog = float(np.clip((end_s - start_s) / max(1.0, goal_s - start_s), 0.0, 1.0))
    return 0.10 * prog


def _run_worker_job(job: dict) -> dict:
    global _W_MODEL
    layout = int(job["layout"])
    branch = int(job["branch"])
    delay = int(job.get("delay", 100))
    mode = job["mode"]

    ex = stage.EX
    history = ex.reset(layout, branch, delay, "v13")
    env = ex.env
    shield = env.safety
    shield.continuity_settings, shield.continuity_pool = _W_SETTINGS, None
    shield.progress_settings, shield.progress_pool = _W_LEGACY, None
    shield.policy_mode = mode
    shield.rl_deterministic = bool(job.get("deterministic", False))

    if mode == "forced_action":
        shield.forced_action_id = int(job["action_id"])
        shield.rl_model = None
    elif mode == "rl":
        use_topo = bool(job["use_topo_reach"])
        hidden = int(job.get("hidden", 64))
        if _W_MODEL is None or _W_MODEL.use_topo_reach != use_topo or _W_MODEL.hidden != hidden:
            _W_MODEL = AnticipatoryActorCritic(N_ACTIONS, use_topo_reach=use_topo, hidden=hidden)
        _W_MODEL.load_state_dict(job["state_dict"])
        _W_MODEL.eval()
        shield.rl_model = _W_MODEL
        if "seed" in job:
            torch.manual_seed(int(job["seed"]))
            np.random.seed(int(job["seed"]) % (2**32 - 1))

    start_xy = env.ego[:2].copy()
    terminal = ex.rollout(env, history, "v13", 0)
    res = result(env, terminal)
    rew = _episode_reward(env, res, start_xy)

    trace = []
    for step in shield.rl_trace:
        trace.append(dict(
            tick=step["tick"],
            obs=step["obs"].astype(np.float32),
            mask=step["mask"].astype(np.float32),
            action=int(step["action"]),
            logp=float(step["logp"]),
            value=float(step["value"]),
        ))

    return dict(
        layout=layout,
        branch=branch,
        family=ex.registry[layout]["family"],
        goal=bool(res["goal"]),
        contact=bool(res["contact"]),
        seconds=float(res["seconds"]),
        reward=float(rew),
        trace=trace,
        action_id=int(job.get("action_id", -1)),
    )


def partition_train_layouts(train_split):
    """Deterministically split 180 train layouts into 156 train_fit + 24 train_val (strictly inside train)."""
    tc_isl = sorted([r["id"] for r in train_split.layouts if r["family"] == "two_channels" and r.get("motif") in ("open", "offset")])
    tc_ape = sorted([r["id"] for r in train_split.layouts if r["family"] == "two_channels" and r.get("motif") == "aperture"])
    pb = sorted([r["id"] for r in train_split.layouts if r["family"] == "passing_bay"])
    bc = sorted([r["id"] for r in train_split.layouts if r["family"] == "blind_crossing"])

    # Pick evenly spaced held-out train_val layouts: 8 tc_isl + 4 tc_ape + 8 pb + 4 bc = 24 layouts (96 episodes)
    def pick_val(ids, k):
        val_idx = set(np.linspace(2, len(ids) - 3, k, dtype=int).tolist())
        val = [ids[i] for i in range(len(ids)) if i in val_idx]
        fit = [ids[i] for i in range(len(ids)) if i not in val_idx]
        return fit, val

    tc_isl_fit, tc_isl_val = pick_val(tc_isl, 8)
    tc_ape_fit, tc_ape_val = pick_val(tc_ape, 4)
    pb_fit, pb_val = pick_val(pb, 8)
    bc_fit, bc_val = pick_val(bc, 4)

    fit_by_fam = dict(
        two_channels_island=tc_isl_fit,
        two_channels_aperture=tc_ape_fit,
        two_channels=tc_isl_fit + tc_ape_fit,
        passing_bay=pb_fit,
        blind_crossing=bc_fit,
    )
    val_layouts = tc_isl_val + tc_ape_val + pb_val + bc_val
    return fit_by_fam, val_layouts


def collect_warmstart_bank(train_split, fit_by_fam: dict, out_path: Path, workers: int):
    """Collect clean Epoch-0 multi-action rollouts across all 32 train_fit island layouts + 20 pb + 4 bc."""
    if out_path.exists():
        print(f"[Warmstart v2] Loading existing train-split bank from {out_path}", flush=True)
        data = np.load(str(out_path), allow_pickle=True)
        return {k: data[k] for k in ("obs", "mask", "action", "reward", "layout", "branch", "family")}

    pb_ids = fit_by_fam["passing_bay"]
    pb_sub = [pb_ids[i] for i in np.linspace(0, len(pb_ids) - 1, 20, dtype=int)]
    bc_ids = fit_by_fam["blind_crossing"]
    bc_sub = [bc_ids[i] for i in np.linspace(0, len(bc_ids) - 1, 4, dtype=int)]

    chosen = (
        [("two_channels", lid) for lid in fit_by_fam["two_channels_island"]]  # ALL 32 non-val island layouts!
        + [("passing_bay", lid) for lid in pb_sub]
        + [("blind_crossing", lid) for lid in bc_sub]
    )
    jobs = []
    for fam, lid in chosen:
        acts = (0,) if fam == "blind_crossing" else ((0, 1, 2, 3) if fam == "passing_bay" else (0, 1, 2, 3, 4))
        for b in range(len(train_split.branches)):
            for a in acts:
                jobs.append(dict(layout=int(lid), branch=int(b), delay=100, mode="forced_action", action_id=int(a)))

    print(f"[Warmstart v2] Collecting {len(jobs)} train-split rollouts across {len(chosen)} fit layouts on {workers} workers...", flush=True)
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=("train",)) as pool:
        results = list(pool.map(_run_worker_job, jobs))
    print(f"[Warmstart v2] Collected {len(results)} rollouts in {perf_counter() - t0:.1f}s (contacts={sum(r['contact'] for r in results)})", flush=True)

    for fam in ("two_channels", "passing_bay", "blind_crossing"):
        sub = [r for r in results if r["family"] == fam]
        by_a = defaultdict(list)
        for r in sub:
            by_a[r["action_id"]].append(r["goal"])
        stats = {ACTION_NAMES[a]: f"{sum(v)}/{len(v)} ({100*np.mean(v):.1f}%)" for a, v in sorted(by_a.items())}
        print(f"  [Train Bank v2 {fam}]: {stats}", flush=True)

    obs_list, mask_list, act_list, rew_list, lid_list, br_list, fam_list = [], [], [], [], [], [], []
    for r in results:
        if not r["trace"]:
            continue
        step = r["trace"][0]  # Clean Epoch-0 decision!
        obs_list.append(step["obs"])
        mask_list.append(step["mask"])
        act_list.append(step["action"])
        rew_list.append(r["reward"])
        lid_list.append(r["layout"])
        br_list.append(r["branch"])
        fam_list.append(r["family"])

    bank = dict(
        obs=np.asarray(obs_list, dtype=np.float32),
        mask=np.asarray(mask_list, dtype=np.float32),
        action=np.asarray(act_list, dtype=np.int64),
        reward=np.asarray(rew_list, dtype=np.float32),
        layout=np.asarray(lid_list, dtype=np.int64),
        branch=np.asarray(br_list, dtype=np.int64),
        family=np.asarray(fam_list, dtype=object),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **bank)
    return bank


def warmstart_model(model: AnticipatoryActorCritic, bank: dict, device: torch.device,
                    epochs: int = 120, lr: float = 1e-3, temp: float = 0.08) -> dict:
    """Advantage-weighted POMDP expected-return initialization on GPU."""
    # Deduplicate (layout, action) -> mean expected return across all 4 branches (exact POMDP Q(o0, a)!)
    by_la_rews = defaultdict(list)
    by_la_sample = {}
    for i in range(len(bank["obs"])):
        key = (int(bank["layout"][i]), int(bank["action"][i]))
        by_la_rews[key].append(float(bank["reward"][i]))
        if key not in by_la_sample:
            by_la_sample[key] = (bank["obs"][i], bank["mask"][i])

    # Group by layout to compute exact layout-level Q(o0, a) and V*(o0)
    by_l = defaultdict(dict)
    for (lid, a), rs in by_la_rews.items():
        by_l[lid][a] = float(np.mean(rs))

    obs_u, mask_u, act_u, w_u, q_u = [], [], [], [], []
    for lid, a_map in by_l.items():
        # Filter out masked actions (e.g., C40 on non-island layouts) consistently with current legality mask
        valid_a_map = {}
        for a, qv in a_map.items():
            o0, m0 = by_la_sample[(lid, a)]
            m_clean = m0.copy()
            if o0[22] < 0.5:  # has_island == 0 -> mask C40
                m_clean[1] = 0.0
            if m_clean[a] > 0.5:
                valid_a_map[a] = (qv, o0, m_clean)
        if not valid_a_map:
            continue
        q_max = max(v[0] for v in valid_a_map.values())
        for a, (qv, o0, m_clean) in valid_a_map.items():
            obs_u.append(o0)
            mask_u.append(m_clean)
            act_u.append(a)
            q_u.append(qv)
            adv = qv - q_max
            w_u.append(float(np.exp(np.clip(adv / temp, -10.0, 0.0))))

    obs_t = torch.as_tensor(np.asarray(obs_u), dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.asarray(mask_u), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.asarray(act_u), dtype=torch.long, device=device)
    w_t = torch.as_tensor(np.asarray(w_u), dtype=torch.float32, device=device)
    q_t = torch.as_tensor(np.asarray(q_u), dtype=torch.float32, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    last_stats = {}
    for _ in range(epochs):
        logits, vals = model(obs_t, mask_t)
        log_probs = F.log_softmax(logits, dim=-1)
        nll = -log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
        pi_loss = (w_t * nll).sum() / (w_t.sum() + 1e-6)
        vf_loss = 0.5 * F.mse_loss(vals, q_t)
        ent = -(torch.softmax(logits, dim=-1) * log_probs.clamp_min(-20.0)).sum(dim=-1).mean()
        loss = pi_loss + 0.5 * vf_loss - 0.01 * ent
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        last_stats = dict(warm_pi_loss=float(pi_loss.item()), warm_vf_loss=float(vf_loss.item()), warm_ent=float(ent.item()))
    return last_stats


def eval_train_val(pool, model: AnticipatoryActorCritic, val_layouts: list[int], n_branches: int) -> dict:
    """Deterministic evaluation on the 24 held-out train_val layouts (96 episodes, strictly train split)."""
    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    jobs = [
        dict(layout=int(lid), branch=int(b), delay=100, mode="rl",
             use_topo_reach=model.use_topo_reach, hidden=model.hidden,
             deterministic=True, state_dict=cpu_sd)
        for lid in val_layouts for b in range(n_branches)
    ]
    eps = list(pool.map(_run_worker_job, jobs))
    acts = Counter(ACTION_NAMES[e["trace"][0]["action"]] for e in eps if e["trace"])
    by_f = defaultdict(list)
    for e in eps:
        by_f[e["family"]].append(int(e["goal"]))
    return dict(
        val_goals=int(sum(e["goal"] for e in eps)),
        val_total=len(eps),
        val_sr=float(np.mean([e["goal"] for e in eps])),
        val_reward=float(np.mean([e["reward"] for e in eps])),
        val_contacts=int(sum(e["contact"] for e in eps)),
        val_tc_sr=float(np.mean(by_f["two_channels"])) if by_f["two_channels"] else 0.0,
        val_pb_sr=float(np.mean(by_f["passing_bay"])) if by_f["passing_bay"] else 0.0,
        val_acts=dict(acts),
    )


def train_single_model(
    name: str,
    use_topo_reach: bool,
    train_split,
    fit_by_fam: dict,
    val_layouts: list[int],
    bank: dict,
    out_dir: Path,
    device: torch.device,
    workers: int,
    ppo_iters: int,
    layouts_per_iter: int,
    seed: int,
):
    print(f"\n================ ROUND-2 TRAINING {name} (use_topo_reach={use_topo_reach}, device={device}) ================", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = AnticipatoryActorCritic(N_ACTIONS, use_topo_reach=use_topo_reach, hidden=64).to(device)
    warm_stats = warmstart_model(model, bank, device, epochs=120, lr=1e-3, temp=0.08)
    print(f"[{name}] Warmstart done: {warm_stats}", flush=True)

    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(models_dir / f"{name}_warmstart.pt", model, dict(name=name, stage="warmstart", **warm_stats))

    ppo_cfg = PPOConfig(lr=1.8e-4, gamma=0.99, gae_lambda=0.95, clip_eps=0.18, vf_coef=0.5, ent_coef=0.015, epochs=6, batch_size=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.lr, weight_decay=1e-4)
    n_branches = len(train_split.branches)

    history = []
    val_history = []
    best_val_key = (-1, -1e9)
    best_path = models_dir / f"{name}.pt"

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=("train",)) as pool:
        # Evaluate warmstart on held-out train_val (iter 0)
        v0 = eval_train_val(pool, model, val_layouts, n_branches)
        val_history.append(dict(iteration=0, **v0))
        print(f"  [{name} VAL iter 00] {v0['val_goals']}/{v0['val_total']} ({100*v0['val_sr']:.1f}%) rew={v0['val_reward']:.3f} tc={100*v0['val_tc_sr']:.1f}% pb={100*v0['val_pb_sr']:.1f}% acts={v0['val_acts']}", flush=True)
        best_val_key = (v0["val_goals"], v0["val_reward"])
        save_checkpoint(best_path, model, dict(name=name, best_iter=0, **v0, use_topo_reach=use_topo_reach))

        for it in range(1, ppo_iters + 1):
            t_it = perf_counter()
            # Paired-layout GRPO-PPO: sample layouts_per_iter//2 layouts and run TWO paired policy samples per layout
            # across all 4 branches -> eliminates cross-layout difficulty variance!
            n_lay = max(4, layouts_per_iter // 2)
            n_tc_isl = min(len(fit_by_fam["two_channels_island"]), max(1, int(round(n_lay * 0.625))))
            n_pb = min(len(fit_by_fam["passing_bay"]), max(1, int(round(n_lay * 0.25))))
            n_bc = max(1, n_lay - n_tc_isl - n_pb)
            sampled = (
                list(rng.choice(fit_by_fam["two_channels_island"], size=n_tc_isl, replace=False))
                + list(rng.choice(fit_by_fam["passing_bay"], size=n_pb, replace=False))
                + list(rng.choice(fit_by_fam["blind_crossing"], size=n_bc, replace=False))
            )

            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            # Run 2 paired stochastic arms per sampled layout (arm 0 and arm 1 use distinct action seeds;
            # each arm runs the SAME sampled action across all 4 branches via layout-level seed!)
            jobs = []
            for idx_l, lid in enumerate(sampled):
                for arm in (0, 1):
                    # Arm 0 & Arm 1 share the same layout seed across all 4 branches so epoch-0 action is paired cleanly!
                    arm_seed = seed * 10000 + it * 200 + idx_l * 10 + arm
                    for b in range(n_branches):
                        jobs.append(dict(
                            layout=int(lid),
                            branch=int(b),
                            delay=100,
                            mode="rl",
                            use_topo_reach=use_topo_reach,
                            hidden=64,
                            deterministic=(arm == 0 and it % 2 == 0),  # Pair greedy arm vs exploratory arm!
                            state_dict=cpu_sd,
                            seed=arm_seed,
                            pair_key=(int(lid), arm),
                        ))

            episodes = list(pool.map(_run_worker_job, jobs))

            # Group by (layout, arm) to compute exact POMDP expected return E_b[R(layout, a_arm)]
            by_la = defaultdict(list)
            for ep, job in zip(episodes, jobs):
                by_la[job["pair_key"]].append(ep)

            by_layout_arms = defaultdict(list)
            for (lid, arm), eps in by_la.items():
                if not eps[0]["trace"]:
                    continue
                mean_r = float(np.mean([e["reward"] for e in eps]))
                step0 = eps[0]["trace"][0]
                by_layout_arms[lid].append((arm, step0, mean_r, eps))

            obs_b, mask_b, act_b, logp_b, ret_b, adv_b = [], [], [], [], [], []
            act_counts = Counter()
            fam_goals = defaultdict(list)
            for ep in episodes:
                fam_goals[ep["family"]].append(int(ep["goal"]))

            for lid, arms_data in by_layout_arms.items():
                # Exact layout-centered baseline (GRPO): eliminates cross-layout difficulty noise!
                layout_mean_r = float(np.mean([x[2] for x in arms_data]))
                for arm, step0, mean_r, eps in arms_data:
                    act_counts[ACTION_NAMES[step0["action"]]] += len(eps)
                    # Combine layout-centered relative return (0.75) + critic-centered advantage (0.25)
                    rel_adv = mean_r - layout_mean_r
                    vf_adv = mean_r - float(step0["value"])
                    # When both arms picked the same action, rel_adv=0 so use mild vf_adv; when distinct, sharp GRPO signal!
                    acts_set = {x[1]["action"] for x in arms_data}
                    comb_adv = (rel_adv if len(acts_set) > 1 else 0.25 * vf_adv)
                    # Repeat weight proportional to branch count for balanced critic & policy gradient
                    obs_b.append(step0["obs"])
                    mask_b.append(step0["mask"])
                    act_b.append(step0["action"])
                    logp_b.append(step0["logp"])
                    ret_b.append(mean_r)
                    adv_b.append(comb_adv)

            # Skip normalization collapse if all advantages are ~0; otherwise scale cleanly without blowing up noise
            adv_arr = np.asarray(adv_b, dtype=np.float32)
            adv_scale = max(0.08, float(adv_arr.std()))
            adv_norm = adv_arr / adv_scale

            batch = dict(
                obs=np.asarray(obs_b, dtype=np.float32),
                mask=np.asarray(mask_b, dtype=np.float32),
                action=np.asarray(act_b, dtype=np.int64),
                logp=np.asarray(logp_b, dtype=np.float32),
                ret=np.asarray(ret_b, dtype=np.float32),
                adv=adv_norm,
            )
            upd = ppo_update(model, optimizer, batch, ppo_cfg, device, normalize_adv=False)

            frac = 1.0 - (it / float(ppo_iters + 2))
            for pg in optimizer.param_groups:
                pg["lr"] = max(4e-5, ppo_cfg.lr * frac)
            ppo_cfg.ent_coef = max(0.003, 0.015 * frac)

            mean_rew = float(np.mean([e["reward"] for e in episodes]))
            succ_rate = float(np.mean([e["goal"] for e in episodes]))
            contacts = int(sum(e["contact"] for e in episodes))
            tc_sr = float(np.mean(fam_goals["two_channels"])) if fam_goals["two_channels"] else 0.0
            pb_sr = float(np.mean(fam_goals["passing_bay"])) if fam_goals["passing_bay"] else 0.0
            bc_sr = float(np.mean(fam_goals["blind_crossing"])) if fam_goals["blind_crossing"] else 0.0
            elapsed = perf_counter() - t_it

            row = dict(
                iteration=it,
                episodes=len(episodes),
                transitions=len(obs_b),
                mean_reward=mean_rew,
                train_success_rate=succ_rate,
                tc_success_rate=tc_sr,
                pb_success_rate=pb_sr,
                bc_success_rate=bc_sr,
                contacts=contacts,
                action_dist=dict(act_counts),
                elapsed_s=round(elapsed, 2),
                **upd,
            )
            history.append(row)
            print(
                f"[{name}] iter {it:02d}/{ppo_iters:02d} ({elapsed:4.1f}s) | rew={mean_rew:.3f} sr={100*succ_rate:5.1f}% "
                f"(tc={100*tc_sr:4.1f}% pb={100*pb_sr:4.1f}% bc={100*bc_sr:5.1f}%) contacts={contacts} "
                f"ent={upd['entropy']:.3f} vf={upd['vf_loss']:.3f} acts={dict(act_counts)}",
                flush=True,
            )

            # Held-out train_val checkpoint check every 4 iterations
            if it % 4 == 0 or it == ppo_iters:
                vk = eval_train_val(pool, model, val_layouts, n_branches)
                val_history.append(dict(iteration=it, **vk))
                print(f"  [{name} VAL iter {it:02d}] {vk['val_goals']}/{vk['val_total']} ({100*vk['val_sr']:.1f}%) rew={vk['val_reward']:.3f} tc={100*vk['val_tc_sr']:.1f}% pb={100*vk['val_pb_sr']:.1f}% acts={vk['val_acts']}", flush=True)
                cur_key = (vk["val_goals"], vk["val_reward"])
                if cur_key >= best_val_key:
                    best_val_key = cur_key
                    save_checkpoint(best_path, model, dict(name=name, best_iter=it, **vk, use_topo_reach=use_topo_reach))

    save_checkpoint(models_dir / f"{name}_final.pt", model, dict(name=name, stage="final", use_topo_reach=use_topo_reach))
    hist_path = out_dir / "training" / f"history_{name}.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    save(hist_path, dict(name=name, use_topo_reach=use_topo_reach, warmstart=warm_stats, history=history, val_history=val_history))
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("reports/PI_ANTICIPATORY_RL"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--ppo-iters", type=int, default=16)
    parser.add_argument("--layouts-per-iter", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--only", choices=("all", "full", "no_reach", "bank"), default="all")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    train_split = load_split("train")
    assert len(train_split.layouts) == 180 and train_split.name == "train"
    fit_by_fam, val_layouts = partition_train_layouts(train_split)
    print(f"Train split partition: fit_tc_isl={len(fit_by_fam['two_channels_island'])}, fit_tc_ape={len(fit_by_fam['two_channels_aperture'])}, fit_pb={len(fit_by_fam['passing_bay'])}, fit_bc={len(fit_by_fam['blind_crossing'])}, held_out_train_val={len(val_layouts)}", flush=True)

    bank_path = args.out_dir / "training" / "warmstart_bank_v2.npz"
    bank = collect_warmstart_bank(train_split, fit_by_fam, bank_path, workers=args.workers)
    if args.only == "bank":
        return

    if args.only in ("all", "no_reach"):
        train_single_model(
            "rl_no_reachability", False, train_split, fit_by_fam, val_layouts, bank, args.out_dir,
            device, args.workers, args.ppo_iters, args.layouts_per_iter, args.seed,
        )
    if args.only in ("all", "full"):
        train_single_model(
            "rl_full_topo_reach", True, train_split, fit_by_fam, val_layouts, bank, args.out_dir,
            device, args.workers, args.ppo_iters, args.layouts_per_iter, args.seed,
        )


if __name__ == "__main__":
    main()
