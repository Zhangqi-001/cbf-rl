"""Preserve an actual observation boundary without serializing live advisers."""
import gzip
from pathlib import Path

import cloudpickle

from .common import save, sha
from .one_handoff_probe import clone
from .intervention_data import write_trace


def freeze(env):
    """Copy a pre-decision plant/controller boundary without live processes."""
    names = ('adviser', 'primary_adviser', 'reserve_adviser', 'observed_adviser', 'reference_adviser',
             'early_selector', 'late_selector', 'contract_selector', 'relative_selector',
             'post_default_capture_callback', '_progress_watchdog_adviser',
             '_progress_watchdog_reserve_swap')
    previous = {name:getattr(env, name, None) for name in names}
    try:
        for name in names:
            setattr(env, name, None)
        snapshot = clone(env)
        snapshot.callback.model = None
    finally:
        for name, value in previous.items():
            setattr(env, name, value)
    return snapshot


def write_snapshot(snapshot, records, destination, metadata=None, boundary='pre_decision'):
    destination = Path(destination)
    assert not destination.exists()
    env = snapshot
    destination.mkdir(parents=True)
    prefix, digest = write_trace(destination / 'prefix.jsonl.gz', records)
    with gzip.open(destination / 'source.pkl.gz', 'wb') as stream:
        cloudpickle.dump(snapshot, stream, protocol=5)
    receipt = dict(captured=True, tick=env.tick,
        source_tick=env.tick, source_sha256=sha(destination / 'source.pkl.gz'),
        geometric_prefix_sha256=digest, prefix_trace=prefix,
        state=env.ego, current=env.current,
        reference_shape=None if env.online_reference is None else list(env.online_reference.shape),
        flags={name:getattr(env, name, None) for name in ('early_contract_used',
            'late_contract_used', 'contract_used', 'contract_until', 'online_next',
            'rolling_detected', 'online_event_driven', '_return_controller_flags')},
        actual_observation_boundary=boundary == 'pre_decision', boundary=boundary,
        no_future_observation_used=True,
        independent_test=False)
    if metadata:
        assert not receipt.keys() & metadata.keys()
        receipt.update(metadata)
    save(destination / 'source.json', receipt)


def capture(env, records, destination):
    snapshot = freeze(env)
    try:
        write_snapshot(snapshot, records, destination)
    finally:
        snapshot.close()
