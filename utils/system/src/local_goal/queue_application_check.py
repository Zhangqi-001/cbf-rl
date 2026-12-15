"""Verify applications and legitimate state-incompatible queue rejections."""
import numpy as np


def verify_application(rows, cfg):
    accepted_errors = []
    rejected = []
    raw_errors = []
    rate = np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt']
    for before, after in zip(rows, rows[1:]):
        scheduled = np.asarray(before['timing']['scheduled_action'])
        previous = np.asarray(before['physical_input'])
        physical = np.asarray(after['physical_input'])
        error = float(np.max(abs(scheduled-physical)))
        raw_errors.append(error)
        assert float(np.max(abs(physical-previous)-rate)) <= 1e-7
        state_error = after['timing']['application_state_error']
        if state_error <= cfg['stage3e_state_tolerance']:
            assert error < 1e-7, (after['t'], error, state_error)
            accepted_errors.append(error)
            continue
        carry_error = float(np.max(abs(physical-previous)))
        assert carry_error < 1e-7, (after['t'], error, carry_error)
        rejected.append(dict(time=after['t'], state_error=state_error,
            scheduled_input=scheduled.tolist(), retained_input=physical.tolist(),
            carry_input_error=carry_error, scheduled_input_difference=error))
    return dict(maximum_accepted_application_error=max(accepted_errors, default=0.),
        maximum_raw_schedule_difference=max(raw_errors, default=0.),
        valid_state_incompatibility_rejections=len(rejected), rejections=rejected,
        applied_or_legitimately_rejected=True)
