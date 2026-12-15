"""Small project-only progress snapshot."""
import json
from pathlib import Path

root = Path('results/stage3c_20261105')
for phase in ['gate_v1', 'regression', 'fresh', 'exploration']:
    folder = root/phase
    if not folder.exists():
        continue
    state = json.loads((folder/'batch_status.json').read_text())
    rows = [json.loads(p.read_text()) for p in folder.glob('*/rows/*.json')]
    methods = {}
    for r in rows:
        item = methods.setdefault(r['method'], dict(episodes=0, success=0, flags=0, contacts=0, steps=0))
        for key, value in [('episodes', 1), ('success', r['success']), ('flags', r['collision']),
                           ('contacts', r['geometric_contact']), ('steps', r['steps'])]:
            item[key] += value
    print(json.dumps(dict(phase=phase, status=state['status'], workers=state['workers'], methods=methods)))
if (root/'failure_diagnosis.json').exists():
    rows = json.loads((root/'failure_diagnosis.json').read_text())
    print(json.dumps(dict(exact_failure_replays=len(rows), new_tail_causes=sum(r['cause']=='new_window_tail' for r in rows))))
