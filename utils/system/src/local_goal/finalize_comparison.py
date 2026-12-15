"""Generate complete matched comparisons only after all fixed grids finish."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT, read, save
from .continue_evaluation import wait_receipt


def main():
    folder = ROOT/'evaluation_queue/final_analysis'
    folder.mkdir(parents=True, exist_ok=True)
    baseline = [ROOT/'evaluation'/f'independent_baselines_part{i}' for i in range(4)]
    seeds = [ROOT/'evaluation'/f'independent_final_seeds_part{i}' for i in range(2)]
    layers = ROOT/'evaluation/independent_execution_layers'
    development = [ROOT/'evaluation'/n for n in ['development_layers_v3_cached', 'plain500k_development',
        'masked_v3b_selector_development', 'masked_v3b_ablation_development',
        'masked_actor500k_development', 'replications_and_historical_development']]
    records = []

    def run(name, module, *args, receipt=None):
        if receipt and receipt.exists():
            return
        command = [sys.executable, '-X', 'utf8', '-u', '-m', f'src.local_goal.{module}', *map(str, args)]
        with (folder/f'{name}.stdout.log').open('a', encoding='utf-8') as stdout, \
             (folder/f'{name}.stderr.log').open('a', encoding='utf-8') as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            record = dict(name=name, command=command, pid=process.pid, status='running',
                started_at=datetime.now(timezone.utc).isoformat())
            records.append(record)
            save(folder/'status.json', dict(jobs=records))
            code = process.wait()
            record.update(exit_code=code, status='completed' if code == 0 else 'failed')
            save(folder/'status.json', dict(jobs=records))
            if code:
                raise RuntimeError(f'{name} failed; inspect {folder/name}.stderr.log')
            if receipt:
                assert receipt.exists(), receipt

    # Development and real-clock analysis can finish while independent grids
    # are still running. No partial grid enters a pooled comparison.
    wait_receipt(development[-1], 'completed.json')
    dev_analysis = ROOT/'analysis/all_seed_development'
    run('all_seed_development', 'comparison', '--runs', *development,
        '--references', 'frozen_sac', 'plain_residual_500k', 'masked_outcome_residual_500k',
        '--output', dev_analysis, '--report', 'research/LOCAL_GOAL_ALL_SEED_DEVELOPMENT.md',
        receipt=dev_analysis/'receipt.json')
    run('development_figures', 'comparison_figures', '--analysis', dev_analysis,
        '--output', ROOT/'figures/all_seed_development',
        receipt=ROOT/'figures/all_seed_development/receipt.json')
    wall = ROOT/'wall/matched500k_20261108'
    wait_receipt(wall, 'completed.json')
    run('runtime', 'runtime', '--run', wall, '--report', 'research/LOCAL_GOAL_RUNTIME_COMPARISON.md',
        receipt=wall/'runtime.json')
    reserved = ROOT/'wall/reserved_cpu_20261108'
    wait_receipt(reserved, 'completed.json')
    assert read(reserved/'completed.json')['all_surviving_affinities_restored']
    run('reserved_runtime_figures_v2', 'runtime_figures', '--run', reserved/'wall',
        '--output', ROOT/'figures/reserved_runtime_v2', receipt=ROOT/'figures/reserved_runtime_v2/receipt.json')
    request_spans = ROOT/'wall/request_spans_reserved_20261108'
    wait_receipt(request_spans, 'completed.json')
    assert read(request_spans/'completed.json')['all_surviving_affinities_restored']
    assert (request_spans/'wall/request_span_metrics.json').exists()
    run('request_span_figures', 'request_span_figures', '--run', request_spans/'wall',
        '--output', ROOT/'figures/request_spans_v2', receipt=ROOT/'figures/request_spans_v2/receipt.json')
    wait_receipt(ROOT/'evaluation/v4_single_macro_key', 'completed.json')
    for dependency in seeds:
        wait_receipt(dependency, 'completed.json')
    independent = ROOT/'analysis/independent_all_seeds'
    run('independent_all_seeds', 'comparison', '--runs', *baseline, *seeds,
        '--references', 'frozen_sac', 'plain_residual_500k', 'masked_outcome_residual_500k',
        '--output', independent, '--report', 'research/LOCAL_GOAL_INDEPENDENT_ALL_SEEDS.md',
        receipt=independent/'receipt.json')
    seed_analysis = ROOT/'analysis/independent_three_seed_matched'
    run('crossed_seed_analysis', 'seed_analysis', '--runs', *baseline, *seeds,
        '--output', seed_analysis, '--report', 'research/LOCAL_GOAL_THREE_SEED_REPORT.md',
        receipt=seed_analysis/'receipt.json')
    run('independent_contacts', 'failure_summary', '--runs', *baseline, *seeds,
        '--output', ROOT/'diagnosis/independent_all_seed_contacts',
        receipt=ROOT/'diagnosis/independent_all_seed_contacts/receipt.json')
    run('independent_seed_figures', 'comparison_figures', '--analysis', independent,
        '--output', ROOT/'figures/independent_all_seeds',
        receipt=ROOT/'figures/independent_all_seeds/receipt.json')
    wait_receipt(layers, 'completed.json')
    combined = ROOT/'analysis/independent_all_methods'
    run('all_independent_methods', 'comparison', '--runs', *baseline, *seeds, layers,
        '--references', 'frozen_sac', 'plain_residual_500k', 'masked_outcome_residual_500k',
        '--output', combined, '--report', 'research/LOCAL_GOAL_INDEPENDENT_ALL_METHODS.md',
        receipt=combined/'receipt.json')
    run('all_independent_figures', 'comparison_figures', '--analysis', combined,
        '--output', ROOT/'figures/independent_all_methods',
        receipt=ROOT/'figures/independent_all_methods/receipt.json')
    run('refresh_status', 'refresh_status')
    save(folder/'completed.json', dict(jobs=records, complete=True, no_policy_selection_from_test=True,
        goal_marked_complete=False))
    print(dict(completed='full fixed-policy comparisons', goal_marked_complete=False), flush=True)


if __name__ == '__main__':
    main()
