"""Distinguish observed result collection from unobserved worker completion."""
import json
import gzip
from .common import ROOT,METHODS,read,save,runtime_setup


def main():
    runtime_setup();rows=[]
    for method in METHODS:
        g=[read(p) for p in (ROOT/'wall/actual_wall_clock'/method/'rows').glob('*.json')]
        values=[]
        for r in g:
            with gzip.open(r['trace'],'rt') as f:
                for line in f:
                    q=json.loads(line)['timing']
                    if not q['planner_launched']:continue
                    deadline=q['planner_application_s']-.02
                    early_bound=q['planner_start_s']+q['planner_compute_ms']/1000
                    values.append(dict(collected_after_dispatch=q['planner_end_s']>deadline,
                        worker_duration_can_fit=early_bound<=deadline))
        rows.append(dict(method=method,episodes=len(g),requests=len(values),
            collected_after_dispatch=sum(v['collected_after_dispatch'] for v in values),
            late_but_worker_duration_can_fit=sum(v['collected_after_dispatch'] and v['worker_duration_can_fit'] for v in values),
            accepted=sum(r['planner_accepted'] for r in g),stale_rejected=sum(r['stale_rejected'] for r in g),
            selected_controlled_success={p:sum(read(ROOT/'controlled'/p/method/'rows'/f"{r['case_id']}_{method}.json")['success'] for r in g) for p in ['trace_frozen','trace_intervention']},
            actual_wall_success=sum(r['success'] for r in g)))
    save(ROOT/'wall_scheduler_audit.json',dict(scope='Boundary polling collector; worker absolute completion timestamp is absent.',
        inference='Late collection despite a fitting worker duration is compatible with polling delay or OS scheduling; it does not prove the worker finished before the deadline.',results=rows))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
