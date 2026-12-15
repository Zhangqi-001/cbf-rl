"""Execute a concrete observed reference return with fresh window checks."""
from .path_braking_recourse import PrefixPlan
from .conditional_return import ConditionalReturnPlan


class ObservedReferencePlan(PrefixPlan):
    window=25

    def verify(self,safety,state,current,belief):
        detail,path,inputs=ConditionalReturnPlan.verify(self,safety,state,current,belief)
        detail.update(finite_scope='renewed_observed_reference_window',
            positive_detection_already_received=bool(belief.detected_ever),
            actual_reference_return_executed=True)
        return detail,path,inputs
