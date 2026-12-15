"""Explain every loss of a previously valid static backup from saved logs."""
import gzip
import json
from pathlib import Path


def main():
    root = Path('results/stage3c_20261105')
    events = []
    for phase in ['regression', 'fresh', 'exploration']:
        for row_path in (root/phase).glob('*/rows/*.json'):
            row = json.loads(row_path.read_text())
            if not row['static_backup_loss_transitions']:
                continue
            path = row_path.parent.parent/'traces'/f'{row["case_id"]}_{row["method"]}.jsonl.gz'
            with gzip.open(path, 'rt') as stream:
                tr = [json.loads(line) for line in stream]
            for i in range(1, len(tr)):
                if not tr[i-1].get('static_backup_valid') or tr[i].get('static_backup_valid'):
                    continue
                keys = ['t', 'state', 'state_after', 'action', 'static_backup_margin', 'static_valid_plans',
                    'selection', 'valid_plans', 'finite_recovery_valid', 'cbf_enforced', 'cbf_static_residual',
                    'qp_status', 'handover', 'terminal_margin', 'planned_states', 'planned_controls']
                event = dict(case_id=row['case_id'], method=row['method'], split=row['split'],
                    previous={k: tr[i-1].get(k) for k in keys}, current={k: tr[i].get(k) for k in keys})
                events.append(event)
    (root/'static_backup_loss_audit.json').write_text(json.dumps(events, indent=2))
    print(json.dumps([{k: v for k, v in e.items() if k not in ['previous', 'current']} |
        dict(t=e['current']['t'], prior_margin=e['previous']['static_backup_margin'],
             margin=e['current']['static_backup_margin'], selection=e['current']['selection'],
             static_options=e['current']['static_valid_plans'], handover=e['current']['handover']) for e in events]))


if __name__ == '__main__':
    main()
