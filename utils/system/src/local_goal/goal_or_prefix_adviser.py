"""Supplement complete goal programs with the preserved detected-state policy."""

import numpy as np


def _append_undetected_task_repair(public, candidates, detail, horizon):
    """Add one bounded public-map task-repair prefix when it is checked.

    This runs in the adviser worker, concurrently with the already scheduled
    default executor.  Only the current public map/belief is used; the full
    static route is never treated as a dynamic certificate.
    """
    if public.belief.detected_ever:
        return candidates, detail
    goal = np.asarray(public.goal[:2], dtype=float)
    origin = float(np.linalg.norm(np.asarray(public.ego[:2]) - goal))
    existing_progress = max((float(origin - np.linalg.norm(
        np.asarray(candidate['plan'].path)[:, :2] - goal, axis=1).min())
        for candidate in candidates), default=0.)
    if existing_progress >= .05:
        return candidates, detail
    try:
        from .mobile_admission import lawful_view
        from .path_braking_recourse import track as track_reference
        from .path_braking_recourse import PrefixPlan
        current = (public.scheduled['control'] if public.scheduled is not None
                   else public.current)
        reference = getattr(public, 'online_reference', None)
        if reference is not None and len(reference) > 2:
            view = lawful_view(public, public.ego, current, public.belief)
            proposal, tracking = track_reference(
                view, reference, selection_mode='prefix_dynamic_after_detection',
                allow_prefix=True, undetected_prefix_speed=1.2)
            reference_progress = float(origin - np.linalg.norm(
                np.asarray(reference)[:, :2] - goal, axis=1).min())
            reference_check = None if proposal is None else proposal.verify(
                public.safety, public.ego, current, public.belief)[0]
            reference_prefix_progress = (0. if proposal is None else float(origin - np.linalg.norm(
                np.asarray(proposal.path)[:, :2] - goal, axis=1).min()))
            if (proposal is not None and reference_prefix_progress >= .05 and
                    reference_check is not None and reference_check.get('valid', False)):
                proposal._progress_watchdog_task_repair = True
                proposal._progress_watchdog_selection_progress = reference_progress
                proposal._progress_watchdog_future_progress = reference_progress
                proposal._progress_watchdog_check = reference_check
                proposal._progress_watchdog_search = dict(
                    source='existing_online_reference',
                    hidden_truth_used=False, dynamic_certificate=False)
                candidates = list(candidates)
                candidates.append(dict(index=-1001, plan=proposal))
                detail['task_repair'] = dict(
                    found=True, source='existing_online_reference',
                    goal_progress=reference_progress,
                    selection_progress=reference_progress,
                    future_goal_progress=reference_progress,
                    future_turn=True, tracking=tracking,
                    hidden_truth_used=False, dynamic_certificate=False)
                return candidates, detail

        from .nonholonomic_task_path import plan as static_plan
        current = (public.scheduled['control'] if public.scheduled is not None
                   else public.current)
        path, controls, search = static_plan(
            public.map, public.ego, public.goal, public.cfg,
            public.online_guide,
            settings=dict(time_limit_s=.013, maximum_nodes=1200),
            initial_control=current)
        if path is None or controls is None:
            detail['task_repair'] = dict(found=False, search=search,
                                         hidden_truth_used=False,
                                         dynamic_certificate=False)
            return candidates, detail
        public.safety.prepare(public.belief, public.map)
        future_progress = float(origin - search.get('goal_distance', origin))
        attempts = []
        for prefix_horizon in (40, 30, 25, 20, 15, 10, 5):
            if prefix_horizon > len(controls):
                continue
            prefix = PrefixPlan(
                public.tick, path[:prefix_horizon + 1],
                controls[:prefix_horizon], 'progress_task_repair',
                f'static_task_repair_h{prefix_horizon}')
            prefix.execution_horizon = prefix_horizon
            check, _, _ = prefix.verify(
                public.safety, public.ego, current, public.belief)
            prefix_progress = float(origin - np.linalg.norm(
                np.asarray(prefix.path)[:, :2] - goal, axis=1).min())
            attempts.append(dict(horizon=prefix_horizon,
                valid=bool(check.get('valid', False)),
                progress=prefix_progress, future_progress=future_progress,
                static=check.get('static'), full=check.get('full'),
                immediate=check.get('immediate'), reason=check.get('reason')))
            future_turn = (prefix_horizon >= 20 and future_progress >= .05 and
                search.get('static_margin', -np.inf) >= 0.)
            if check.get('valid', False) and (prefix_progress >= .05 or future_turn):
                prefix._progress_watchdog_task_repair = True
                prefix._progress_watchdog_selection_progress = max(
                    prefix_progress, future_progress)
                prefix._progress_watchdog_future_progress = future_progress
                prefix._progress_watchdog_check = check
                prefix._progress_watchdog_search = search
                candidates = list(candidates)
                candidates.append(dict(index=-1001, plan=prefix))
                detail['task_repair'] = dict(
                    found=True, horizon=prefix_horizon,
                    goal_progress=prefix_progress,
                    selection_progress=max(prefix_progress, future_progress),
                    future_goal_progress=future_progress,
                    future_turn=future_turn, check=check, search=search,
                    prefix_attempts=attempts, hidden_truth_used=False,
                    dynamic_certificate=False)
                return candidates, detail
        detail['task_repair'] = dict(
            found=True, reason='no_checked_prefix_with_progress', search=search,
            prefix_attempts=attempts, hidden_truth_used=False,
            dynamic_certificate=False)
    except Exception as exc:
        detail['task_repair'] = dict(
            found=False, reason='task_repair_exception', error=repr(exc),
            hidden_truth_used=False, dynamic_certificate=False)
    return candidates, detail


def candidate_inputs(public, horizon, maximum, speed_cap):
    from .parallel_contract_adviser import candidate_inputs as original

    def prefix_fallback_with_shortening(requested_horizon):
        """Try the requested prefix first, then shorter executable prefixes.

        A rejected goal program often leaves a narrow but still safe immediate
        maneuver.  The old path treated an empty ten-interval bank as a hard
        stop.  Shortening the executable contract keeps the same safety
        verifier and queue admission while allowing the next observation to
        regenerate a maneuver from the newly reached state.
        """
        horizons = [int(requested_horizon)]
        for candidate_horizon in (5, 2):
            if candidate_horizon < requested_horizon:
                horizons.append(candidate_horizon)
        attempted = []
        for fallback_horizon in horizons:
            state, candidates, detail = original(
                public, fallback_horizon, 'observed_prefix_fast', maximum, speed_cap)
            attempted.append(dict(horizon=fallback_horizon, valid=len(candidates),
                total=detail.get('total', 0)))
            if candidates or fallback_horizon == horizons[-1]:
                detail['fallback_horizon_attempts'] = attempted
                detail['fallback_horizon'] = fallback_horizon
                detail['short_horizon_fallback'] = fallback_horizon != requested_horizon
                return state, candidates, detail
        raise AssertionError('unreachable fallback horizon loop')

    if getattr(public, 'goal_program_force_prefix_fallback', False):
        state, candidates, fallback = prefix_fallback_with_shortening(horizon)
        candidates, fallback = _append_undetected_task_repair(
            public, candidates, fallback, horizon)
        fallback.update(advice_kind='observed_prefix_fast', forced_after_goal_rejection=True,
            preserved_prefix_fallback_allowed=True,
            actual_admitted_return_does_not_allow_unlabelled_prefix_replacement=True)
        return state, candidates, fallback

    state, candidates, bank = original(public, horizon, 'observed_goal_program', maximum, speed_cap)
    bank['advice_kind'] = 'observed_goal_program'
    # A short, low-margin goal witness without a dynamic certificate is the
    # exact handoff regime in which a static task witness can hide a bad
    # continuation.  Keep the goal proposal, but add the independently
    # checked observed-prefix bank as a shadow set so the paired outcome head
    # can choose the full feedback contract at the same public state.
    goal_detail = bank.get('goal_program', {})
    goal_parameters = np.asarray(goal_detail.get('parameters', [np.inf, np.inf]),
                                 dtype=float).ravel()
    original_goal_parameters = np.asarray(goal_detail.get(
        'original_parameters', goal_parameters), dtype=float).ravel()
    original_static_margin = float(goal_detail.get(
        'original_static_margin', goal_detail.get('static_margin', -np.inf)))
    committed_input = np.asarray(goal_detail.get(
        'actual_committed_input', [0., 0.]), dtype=float).ravel()
    shadow_goal = bool(
        candidates and not goal_detail.get('dynamic_certificate', False) and
        original_static_margin < .15 and
        original_goal_parameters.size >= 2 and
        float(original_goal_parameters[1]) <= .80 + 1e-8 and
        committed_input.size >= 2 and
        (abs(float(committed_input[1])) >= .50 or
         abs(float(committed_input[0])) >= 1.00))
    if shadow_goal:
        shadow_state, shadow_candidates, shadow_bank = original(
            public, horizon, 'observed_prefix_fast', maximum, speed_cap)
        if shadow_candidates:
            shadow_candidates = [dict(candidate, index=-3000 - int(candidate['index']))
                for candidate in shadow_candidates]
            candidates = list(candidates) + shadow_candidates
            bank['goal_program_shadow_prefix'] = True
            bank['goal_program_shadow_candidate_indices'] = [
                int(candidate['index']) for candidate in shadow_candidates]
            for key in ('_contact_escape_candidates', '_contact_escape_paths',
                        '_contact_escape_controls', '_contact_escape_indices',
                        'contact_escape_extremes'):
                if key in shadow_bank:
                    bank[key] = shadow_bank[key]
            bank['shadow_prefix_detail'] = {
                'total': shadow_bank.get('total', 0),
                'valid': len(shadow_candidates),
                'hidden_truth_used': False,
                'dynamic_certificate': False}
            bank['advice_kind'] = 'observed_prefix_fast'
    if candidates or not getattr(public, 'goal_prefix_fallback_allowed', False):
        bank['preserved_prefix_fallback_allowed'] = getattr(public, 'goal_prefix_fallback_allowed', False)
        return state, candidates, bank
    state, candidates, fallback = prefix_fallback_with_shortening(horizon)
    fallback.update(advice_kind='observed_prefix_fast',
        goal_program_search=bank, preserved_prefix_fallback_allowed=True,
        actual_admitted_return_does_not_allow_unlabelled_prefix_replacement=True)
    return state, candidates, fallback
