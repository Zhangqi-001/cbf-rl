"""Existing checked ten-command prefix on the real wall-paced execution backend."""
from contextlib import contextmanager
import copy
from time import perf_counter,sleep
from types import SimpleNamespace
import numpy as np
from .portable_flow import InformationGoalWallEnv,execution_modules
from .continuous_prefix_data import bank
from src.stage2.safety import SCALE


def lawful_proposal(env,maximum,prefix_ticks):
    # Copy only the numerical proposal state, never a worker pipe or callback.
    memo={id(x):x for x in [env.cfg,env.map,env.graph,env.navigator]}
    fields=['scheduled','current','cfg','mobile_parameters','map','graph','navigator','safety','ego','belief',
        'goal','nominal','tick','current_observation_tick','observe_cached']
    values={k:copy.deepcopy(getattr(env,k),memo) for k in fields}
    values['pending']=None if env.pending is None else {k:env.pending[k] for k in ['observation_tick','apply_tick']}
    return bank(SimpleNamespace(**values),maximum,prefix_ticks)


class PrefixExecutionMixin:
    def reset(self,**kwargs):
        self.prefix_plan=None;self.prefix_until=-1;self.prefix_start=-1
        return super().reset(**kwargs)

    def set_prefix(self,plan,intervals):
        assert plan.tick==self.tick and intervals>0
        self.prefix_plan=plan;self.prefix_start=self.tick;self.prefix_until=self.tick+intervals

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals=[(m,m.feedback,m.checked) for m in execution_modules()]
            self.prefix_active=False
            self.prefix_detail=dict(requested=False,used=False,persistent_certified=False,online_hidden_truth_used=False)
            def make_feedback(old):
                def feedback(safety,state,current,belief):
                    began=perf_counter();result=old(safety,state,current,belief)
                    if self.prefix_plan is not None and self.tick<self.prefix_until:
                        check,path,inputs=self.prefix_plan.verify(safety,state,current,belief)
                        self.prefix_detail.update(requested=True,check=check,start_tick=self.prefix_start,until_tick=self.prefix_until)
                        if check['valid']:
                            self.prefix_active=True;self.mobile_used=self.commit_used=False
                            self.mobile_detail.update(used=False,replaced_by_prefix=True);self.commit_detail.update(used=False,replaced_by_prefix=True)
                            self.mobile_plan=self.committed_flow=None
                            result=dict(control=inputs[1].copy(),path=path[1:].copy(),controls=inputs[1:].copy(),scope='continuous_short_prefix',
                                finite=True,immediate_valid=True,static=check['static'],full=check['full'],immediate=check['immediate'])
                        else:self.prefix_plan=None
                    result['compute_ms']=1000*(perf_counter()-began);return result
                return feedback
            def make_checked(old):
                def checked(safety,path,controls,belief):
                    result=old(safety,path,controls,belief)
                    if self.prefix_active:result.update(prefix_preference_gate=True,prefix_original_finite=result['finite'],finite=False,immediate_valid=False)
                    return result
                return checked
            for m,f,q in originals:m.feedback,m.checked=make_feedback(f),make_checked(q)
            try:yield
            finally:
                for m,f,q in originals:m.feedback,m.checked=f,q

    def decide(self,observation):
        control,timing=super().decide(observation);used=bool(self.prefix_active and not timing['executor_deadline_miss'])
        if used:
            assert not timing['planner_accepted'] and self.prefix_detail['check']['valid']
            assert np.max(abs(self.scheduled['control']-self.prefix_detail['check']['next_input']))<1e-8
        self.prefix_detail['used']=used;timing['continuous_prefix']=self.prefix_detail
        return control,timing


class PrefixWallEnv(PrefixExecutionMixin,InformationGoalWallEnv):
    def decide(self,observation):
        began=perf_counter();old_nominal=self.nominal.copy();old_intent=self.safety.last_intent.copy()
        control,timing=super().decide(observation)
        if self.cfg.get('prefix_stress_tick')==self.tick:
            sleep(self.cfg['prefix_stress_pause_s']);timing['prefix_stress_pause_s']=self.cfg['prefix_stress_pause_s']
        gate=perf_counter();cutoff=(self.tick+1)*self.cfg['dt']-self.cfg['sub_dt'];late=gate-self.wall_started>cutoff
        if late:
            self.scheduled.update(control=self.current.copy(),scope='prefix_outer_deadline_hold',observation_tick=self.current_observation_tick,meta=self.current_meta)
            timing.update(planner_accepted=False,feedback_takeover=False,executor_deadline_miss=True,continuation_scope='prefix_outer_deadline_hold',
                selected_finite=False,selected_immediate=False,selected_margins=dict(static=-100.,full=-100.,immediate=-100.),prefix_outer_deadline_rejection=True)
            self.nominal,self.safety.last_intent=old_nominal,old_intent
            self.safety.previous_intervention=float(np.linalg.norm((self.current-self.nominal)/SCALE));self.last_status=dict(backup_used=True,backup_failure=True)
            self.mobile_plan=self.committed_flow=None
            for key in ['mobile_admission','flow_commitment']:
                if key in timing:timing[key]['dispatched']=False
            if 'task_goal_eligibility' in timing:timing['task_goal_eligibility']['mobile_dispatched']=False
            if timing.get('information_handoff',{}).get('planner_release'):
                timing['information_handoff'].update(planner_release=False,rejected_after_prefix_gate=True)
        if timing['executor_deadline_miss']:
            self.prefix_plan=None;timing['continuous_prefix']['used']=False
        timing.update(actual_dispatch_abs_s=gate,actual_dispatch_s=gate-self.wall_started,final_prefix_cutoff_s=cutoff,
            final_deadline_includes_prefix=True,scheduled_action=self.scheduled['control'].tolist(),
            measured_complete_chain_wall_ms=self.observe_ms+1000*(gate-began),wall_executor_service_ms=self.observe_ms+1000*(gate-began))
        return control,timing
