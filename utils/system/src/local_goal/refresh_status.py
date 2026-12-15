"""Refresh the project record from declared local runs; never infer completion."""
from datetime import datetime,timezone
from pathlib import Path
from .common import ROOT,read,save


def live_runs():
    """Only record this workspace's currently observed module processes."""
    import psutil
    found={}
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            args=process.info['cmdline'] or []
            if '-m' not in args or '--output' not in args:continue
            module=args[args.index('-m')+1]
            if not module.startswith('src.local_goal.'):continue
            if Path(process.cwd()).resolve()!=Path.cwd().resolve():continue
            output=Path(args[args.index('--output')+1]).resolve()
            if output in found and found[output]['module']=='src.local_goal.benchmark' and module!='src.local_goal.benchmark':
                continue
            found[output]=dict(pid=process.pid,module=module,created_at=process.create_time())
        except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError,IndexError):continue
    return found


def main():
    status=read('research/PROJECT_STATUS.json')
    live=live_runs()
    training=[]
    for path in sorted((ROOT/'training').glob('*/status.json')):
        row=read(path)
        provenance=read(path.parent/'provenance.json')
        prefix=read(Path(provenance['resumed_from'])/'state.json') if provenance.get('resumed_from') else None
        initial_steps=sum(prefix['physical_by']) if prefix else 0
        initial_updates=prefix['updates'] if prefix else 0
        training.append(dict(path=path.parent.as_posix(),**{k:row.get(k) for k in
            ['status','variant','seed','physical_steps','updates','actor_updates','device','pid','wall_s']},
            observed_live_process=live.get(path.parent.resolve()),
            newly_executed_physical_steps=(row.get('physical_steps') or sum(row.get('physical_by',[])))-initial_steps,
            newly_executed_updates=(row.get('updates') or 0)-initial_updates))
    branches=[]
    for root in sorted((ROOT/'branches').iterdir()):
        if not root.is_dir():continue
        if (root/'completed.json').exists():
            row=read(root/'completed.json')
            branches.append(dict(path=root.as_posix(),status='completed',**{k:row[k] for k in ['cases','states','branches']}))
        elif (root/'status.json').exists():
            row=read(root/'status.json')
            process=live.get(root.resolve())
            branches.append(dict(path=root.as_posix(),status='running' if process else 'stopped_partial',
                observed_live_process=process,completed_cases=row['completed_cases'],expected_cases=row['expected_cases']))
    evaluations=[]
    for path in sorted((ROOT/'evaluation').glob('*/completed.json')):
        row=read(path)
        evaluations.append(dict(path=path.parent.as_posix(),**row))
    evaluation_progress=[]
    for path in sorted((ROOT/'evaluation').glob('*/status.json')):
        evaluation_progress.append(dict(path=path.parent.as_posix(),**read(path),
            observed_live_process=live.get(path.parent.resolve()),
            complete=(path.parent/'completed.json').exists()))
    independent_episodes=sum(r.get('newly_evaluated_episodes',r['episodes']) for r in evaluations if r.get('independent'))
    external_episodes=0
    for path in sorted((ROOT/'external').glob('*/completed.json')):
        data=read(path)
        external_episodes+=data.get('valid_closed_loop_policy_episodes',0)
    value_fits=[]
    for path in sorted((ROOT/'models').glob('*/receipt.json')):
        row=read(path)
        value_fits.append(dict(path=path.parent.as_posix(),**{k:row.get(k) for k in
            ['format','device','epochs','training_states','validation_states','training_maps',
             'validation_maps','decision_value_supported','ranking_regret','baseline_regret']},
            scope='development fitting and grouped model selection; not independent closed-loop evidence'))
    if any(r['observed_live_process'] for r in training):
        iteration='matched_three_seed_local_gpu_training'
    elif any('independent' in p.as_posix() for p in live):
        iteration='frozen_three_seed_independent_evaluation'
    elif live:
        iteration='local_wall_evaluation_and_mechanism_analysis'
    else:
        iteration='completed_runs_review_and_remaining_research'
    status.update(updated_at=datetime.now(timezone.utc).isoformat(),status='in_progress',
        current_iteration=iteration,
        observed_local_processes={p.as_posix():v for p,v in live.items()},
        formal_physical_steps_this_goal=sum(r['newly_executed_physical_steps'] for r in training),
        actual_updates_this_goal=sum(r['newly_executed_updates'] for r in training),
        training_runs=training,branch_runs=branches,completed_evaluation_runs=evaluations,
        value_fit_runs=value_fits,
        evaluation_progress=evaluation_progress,
        training_event_contact_semantics='conservative collision-stop flag, not dense geometric contact',
        independent_policy_evaluation_episodes=independent_episodes,formal_external_policy_episodes=external_episodes,
        independent_freeze_path='results/local_goal_20261107/independent_freeze_v2.json',
        dynamic_persistent_certificate_coverage_achieved=False,
        stationary_terminal_domain_analysis='research/LOCAL_GOAL_TERMINAL_DOMAIN_ANALYSIS.md',
        scientific_goal_achieved=False,local_gpu_only=True,remote_allowed=False,
        smokes_excluded_from_formal_physical_steps=True)
    wall_runs=[]
    for name in ['matched500k_20261108', 'reserved_cpu_20261108/wall',
                 'request_spans_reserved_20261108/wall']:
        folder=ROOT/'wall'/name
        if not folder.exists():continue
        complete=folder/'completed.json'
        row=dict(path=folder.as_posix(),completed=complete.exists(),
                 observed_live_process=live.get(folder.resolve()),
                 episodes=len(list((folder/'rows').glob('*.json'))),expected=20)
        runtime=folder/'runtime.json'
        if runtime.exists():row['outcomes']=read(runtime)['outcomes']
        wall_runs.append(row)
    status['actual_wall_runs']=wall_runs
    repair=ROOT/'diagnosis/contact_support_repair_comparison'
    if (repair/'receipt.json').exists():
        status['contact_supervision_repair']=dict(report='research/LOCAL_GOAL_CONTACT_SUPERVISION_REPAIR.md',
            receipt=(repair/'receipt.json').as_posix(),independent_test_model_replaced=False,
            additional_actor_physical_steps=0,development_key_episodes=16)
    recovery=ROOT/'diagnosis/v4_recovery_constraint_analysis'
    if (recovery/'summary.json').exists():
        status['recovery_library_diagnosis']=dict(report='research/LOCAL_GOAL_RECOVERY_LIBRARY_DIAGNOSIS.md',
            summary=read(recovery/'summary.json'),
            provenance_amendment=(recovery/'provenance_amendment.json').as_posix())
    consistency=ROOT/'evaluation/v4_single_macro_key'
    if (consistency/'paired_deployment.json').exists():
        status['policy_continuation_diagnosis']=dict(
            report='research/LOCAL_GOAL_POLICY_CONTINUATION_DIAGNOSIS.md',
            groups=read(consistency/'paired_deployment.json')['groups'],
            actor_training_steps=0,independent_test_used=False,
            collision_diagnosis=(ROOT/'diagnosis/v4_single_macro_contacts/receipt.json').as_posix())
    spans=ROOT/'wall/request_spans_reserved_20261108/wall/request_span_metrics.json'
    if spans.exists():
        status['instrumented_request_spans']=dict(report='research/LOCAL_GOAL_RUNTIME_REQUEST_SPANS.md',
            source=spans.as_posix(),complete_software_spans_measured=True,
            hardware_actuation_latency_measured=False,physical_input_source_ids_verified=True)
        decomposition=ROOT/'diagnosis/request_runtime_decomposition_20261108/receipt.json'
        if decomposition.exists():
            status['instrumented_request_spans']['decomposition_receipt']=decomposition.as_posix()
    request_replay=ROOT/'diagnosis/request_interface_parity_20261108/receipt.json'
    if request_replay.exists():
        replay=read(request_replay)
        status['request_feature_replay_interface']=dict(
            entrypoint='python -m src.local_goal.infer',
            example='data/local_goal_dispatch_example.npz',receipt=request_replay.as_posix(),
            methods=len(replay['methods']),frames=sum(r['frames'] for r in replay['methods']),
            maximum_request_difference=max(r['max_abs_request_difference'] for r in replay['methods']),
            physical_plant_steps=0,independent_test_loaded=False)
    controller=ROOT/'evaluation_runtime/automatic_rebalance_20261108/status.json'
    if controller.exists():
        state=read(controller)
        status['evaluation_resource_controller']=dict(status=state['status'],pid=state['pid'],
            receipt=controller.as_posix(),completed_phases=len(state['phases']),
            experiment_definition_changed=False)
    aliases=ROOT/'diagnosis/feature_aliasing_v2_20261108'
    if (aliases/'receipt.json').exists():
        status['exact_feature_aliasing_diagnosis']=dict(
            report='research/LOCAL_GOAL_FEATURE_ALIASING_DIAGNOSIS.md',
            receipt=(aliases/'receipt.json').as_posix(),
            shared_actions=read(aliases/'shared_action_summary.json'),
            frozen_model_scores=(aliases/'model_scores/receipt.json').as_posix(),
            independent_test_loaded=False,parameters_updated=0)
        context=aliases/'context_audit'
        if (context/'receipt.json').exists():
            audit=read(context/'summary.json')
            status['exact_feature_aliasing_diagnosis']['context_audit']=dict(
                receipt=(context/'receipt.json').as_posix(),groups=audit['groups'],
                initial_state_groups=audit['initial_state_groups'],
                both_future_factors_differ_groups=audit['both_factors_differ_groups'],
                state_conditioned_decision_gain_demonstrated=False,models=audit['models'])
    factorial=ROOT/'diagnosis/factorial_futures_20261108'
    if (factorial/'status.json').exists():
        progress=read(factorial/'status.json')
        status['development_future_factor_diagnostic']=dict(
            path=factorial.as_posix(),progress=progress,
            complete=(factorial/'receipt.json').exists(),
            observed_live_process=live.get(factorial.resolve()),
            additional_actor_training_steps=0,independent_test_used=False)
        if (factorial/'analysis/receipt.json').exists():
            result=read(factorial/'analysis/receipt.json')
            status['development_future_factor_diagnostic'].update(
                report='research/LOCAL_GOAL_FUTURE_FACTOR_DIAGNOSIS.md',
                analysis_receipt=(factorial/'analysis/receipt.json').as_posix(),
                total_diagnostic_physical_steps=result['input_total_physical_steps'],
                stopped_contact_summary=read(factorial/'analysis/contacts/summary.json'))
    seed_analysis=ROOT/'analysis/independent_three_seed_matched'
    if (seed_analysis/'receipt.json').exists():
        seed_record=read(seed_analysis/'receipt.json')
        status['complete_three_seed_matched_comparison']=dict(
            report='research/LOCAL_GOAL_THREE_SEED_REPORT.md',
            receipt=(seed_analysis/'receipt.json').as_posix(),
            training_seeds=seed_record['seeds'],
            aggregate=read(seed_analysis/'aggregate.json'),
            crossed_intervals=read(seed_analysis/'crossed_intervals.json'),
            independent_test_model_selection=False)
        paired=ROOT/'diagnosis/independent_three_seed_paired_20261108'
        if (paired/'receipt.json').exists():
            status['complete_three_seed_matched_comparison']['paired_failure_diagnosis']=dict(
                report='research/LOCAL_GOAL_THREE_SEED_FAILURE_DIAGNOSIS.md',
                aggregate=read(paired/'aggregate.json'),
                contact_groups=read(paired/'contact_groups.json'))
    save('research/PROJECT_STATUS.json',status)
    print(dict(formal_physical_steps=status['formal_physical_steps_this_goal'],
               updates=status['actual_updates_this_goal'],scientific_goal_achieved=False),flush=True)


if __name__=='__main__':main()
