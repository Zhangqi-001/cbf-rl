"""Persist a completed-advice boundary with the actual issued default."""
import gzip
from pathlib import Path

import cloudpickle

from .common import save, sha
from .queue_snapshot import write_snapshot


def write_ready(snapshot, result, context, prefix, actual_record, destination, parent_source=None):
    destination = Path(destination)
    event = actual_record['timing']['critical_contract']
    assert (event['execution_admission']['first_command_scheduled'] or
        (event['choice'] == 0 and not event['execution_admission']['first_command_scheduled']))
    assert event['tick'] == snapshot.tick == result['source_tick']
    if event.get('decision_phase') == 'reserve':
        guard = actual_record['timing']['reserve_contract_guard']
        context['outer_return'] = dict(phase=guard['phase'], trigger=guard['trigger'],
            conditional_detail=actual_record['timing']['conditional_return'])
    write_snapshot(snapshot, prefix, destination,
        metadata=dict(parent_source=parent_source, prepared_default_and_completed_advice=True,
            adviser_idle_at_boundary=True, diagnostic_copy_excluded_from_event_service=True,
            contract_version=context['version'], decision_phase=event.get('decision_phase')),
        boundary='after_default_ready_advice')
    payload = destination / 'ready_advice.pkl.gz'
    with gzip.open(payload, 'wb') as stream:
        cloudpickle.dump(dict(result=result, context=context), stream, protocol=5)
    save(destination / 'ready_receipt.json', dict(payload_sha256=sha(payload),
        source_tick=snapshot.tick, actual_first_record=actual_record, original_admission=event,
        original_current=context['original_current'], committed_current=snapshot.current,
        issued_pending_sha256=context['pending_hash'], result_ready_ms=context['ready_ms'],
        candidate_plans=len(result.get('candidate_plans', [])),
        candidate_plans_source_tick=result.get('candidate_plans_source_tick'),
        training_input_compatible_with_actual_source=result.get(
            'training_input_compatible_with_actual_source', False),
        actual_wall_clock=False, independent_test=False))
