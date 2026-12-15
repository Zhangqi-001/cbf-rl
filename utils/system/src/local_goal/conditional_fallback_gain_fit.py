"""One declared objective adjustment after diagnosing compressed paired gains.

The original fitter, model, inputs, labels, validation loss and decision rule
are reused unchanged. Only training gains receive an action-contrast MSE.
"""
from pathlib import Path
import sys

from .common import read,save,sha


def main():
    from . import conditional_fallback_fit as fitting
    import torch
    # Called by the existing fitter only after setup/CUDA initialization.
    original = fitting.proper_loss

    def contrasted(outputs,target_joint,target_time):
        loss = original(outputs,target_joint,target_time)
        reference,conditional,time = outputs
        if reference.ndim != 2:
            return loss  # Validation remains the original proper loss.
        probability = (reference[:,None,:,None]+conditional).exp()
        values = torch.tensor([1.,-1.,-.1,0.],device=time.device)
        event_delta = values[None,:]-values[:,None]
        predicted = (probability*event_delta).sum((-1,-2))-.35*(time-time[:,:1])
        truth = (target_joint*event_delta).sum((-1,-2))-.35*(target_time-target_time[:,:1])
        predicted = torch.cat([torch.zeros_like(predicted[:,:1]),predicted[:,1:]],-1)
        true_difference = truth[:,:,None]-truth[:,None,:]
        predicted_difference = predicted[:,:,None]-predicted[:,None,:]
        pairs = torch.triu_indices(5,5,offset=1,device=time.device)
        extra = (predicted_difference[:,pairs[0],pairs[1]]-
            true_difference[:,pairs[0],pairs[1]]).square().mean(-1)
        return loss+extra[None]

    args = sys.argv
    config = args[args.index('--config')+1]
    output = Path(args[args.index('--output')+1])
    definition = read(config)
    assert definition['objective_adjustment']['weight'] == 1.
    assert definition['variants'] == ['temporal_distribution']
    save(output.parent/'gain_objective_declaration.json',dict(config=config,
        config_sha256=sha(config),argv=[sys.executable,'-X','utf8',*sys.argv],
        reason='Five held-out beneficial action units all passed risk but failed gain; predicted gain magnitudes were compressed.',
        adjustment='Add unweighted MSE of all ten unordered candidate expected utility contrasts to training only.',
        checkpoint_selection_unchanged=True,validation_loss_unchanged=True,
        decision_rule_unchanged=True,extra_head_or_parameters=False,
        fixed_one_weight_not_a_search=True,training_seed_count=1,
        source_sha256={p:sha(p) for p in [__file__,'src/local_goal/conditional_fallback_fit.py',
            'src/local_goal/conditional_fallback_value.py']},
        new_actor_updates=0,new_physical_interactions=0,independent_test=False,
        prospective_evaluation_map_results_not_read=24))
    fitting.proper_loss = contrasted
    try:
        fitting.main()
    finally:
        fitting.proper_loss = original


if __name__=='__main__':
    main()
