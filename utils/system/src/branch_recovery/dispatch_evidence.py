"""Record which safety evidence belongs to the next committed input."""

from hashlib import sha256


def support_id(belief):
    return sha256(belief.active.tobytes()).hexdigest()


def snapshot(safety, belief, accepted, remainder, retained_input, retained_ready_ms,
             queued_control, include_plan=False):
    """Describe the dispatch decision without performing another safety check."""
    if not accepted:
        if retained_input is None:
            return dict(source="unchecked_hold", input=queued_control.copy(), deadline_rejected=True)
        source = "retained_check" if remainder.prefix_samples is None else "retained_local_prefix"
        return dict(source=source, input=queued_control.copy(), deadline_rejected=True,
                    origin_tick=remainder.tick, control_index=belief.tick - remainder.tick,
                    ready_ms=retained_ready_ms, prefix_samples=remainder.prefix_samples)

    plan, detail = safety.certificate, safety.detail
    record = dict(source="fresh_check", input=queued_control.copy(), deadline_rejected=False)
    if plan is None:
        return record
    record.update(origin_tick=plan["origin_tick"], origin_state=plan["origin_state"].copy(),
                  previous=plan["origin_previous"].copy(), first=plan["controls"][0].copy(),
                  end_tick=plan["end_tick"], selection=detail["selection"],
                  support_id=support_id(belief), prediction_version=plan["prediction_version"],
                  finite=bool(detail["finite_recovery_valid"]), exact_rest=bool(detail["strict_terminal_rest"]),
                  margin_m=float(detail["strict_prefix_margin"]),
                  static_margin_m=float(detail["static_backup_margin"]),
                  invariant=bool(detail["invariant_backup_valid"]))
    if include_plan:
        record["controls"] = plan["controls"].copy()
    return record
