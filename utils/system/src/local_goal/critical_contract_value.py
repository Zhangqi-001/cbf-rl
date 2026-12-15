"""Coherent outcome values for paired, controller-specific contracts."""
from pathlib import Path

import numpy as np
import torch

from .current_recourse_value import Value


CLASS_VALUES = (3., -12., -1., -3., -2.)


def context(env):
    """Known task budget and previous execution facts, never future service."""
    selected = getattr(env, 'online_detail', {}).get('rolling_detected', {}).get('selected') or {}
    maximum = env.cfg['max_steps']
    reference = env.online_reference
    offset = 0. if reference is None else np.linalg.norm(reference[:,:2]-env.ego[:2],axis=1).min()/10.
    return np.clip(np.asarray([
        env.tick/maximum, max(0,maximum-env.tick)/maximum,
        max(0,env.prefix_until-env.tick)/50.,
        selected.get('horizon',0)/46.,
        selected.get('desired_speed',0.)/env.cfg['vmax'],
        selected.get('static',0.)/10., selected.get('dynamic',0.)/10.,
        selected.get('static_stopped_tail_margin',0.)/10.,
        env.observe_ms/100., float(getattr(env,'last_timing',{}).get('executor_deadline_miss',False)),
        getattr(env,'stalled_ticks',0)/maximum, offset],dtype=np.float32),-10.,10.)


def value(prediction):
    weights = prediction.new_tensor(CLASS_VALUES)
    return (prediction[..., :5].softmax(-1)*weights).sum(-1) - .35*prediction[..., 5].sigmoid()


def scores(predictions, pessimism=.5, risk_gate=True):
    q = value(predictions)
    relative = q - q[..., :1]
    result = relative.mean(0) - pessimism*relative.std(0, unbiased=False)
    probability = predictions[..., :5].softmax(-1)
    risk = probability[..., 1]
    eligible = risk.mean(0) <= risk[:, :1].mean(0) + .005
    if risk_gate:
        result = torch.where(eligible, result, torch.full_like(result, -1e6))
    result[0] = 0.
    return result, eligible


class Selector:
    def __init__(self, root, device='cpu', pessimism=.5, threshold=.05, risk_gate=True):
        self.device = device
        self.pessimism = pessimism
        self.threshold = threshold
        self.risk_gate = risk_gate
        checkpoint = torch.load(Path(root)/'best.pt', map_location=device, weights_only=False)
        self.normalization = checkpoint['normalization']
        self.state_dim = checkpoint['state_dim']
        self.option_dim = checkpoint['option_dim']
        self.models = []
        for weights in checkpoint['models']:
            model = Value(self.state_dim, self.option_dim, outputs=6).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])

    @torch.inference_mode()
    def choose(self, state, descriptors):
        assert len(state) == self.state_dim
        count = len(descriptors) + 2
        state = np.repeat(np.asarray(state, dtype=np.float32)[None], count, axis=0)
        options = np.zeros((count, self.option_dim), np.float32)
        options[0, -2] = options[-1, -1] = 1.
        if descriptors:
            options[1:-1, :-2] = np.asarray(descriptors)
        norm = self.normalization
        s = np.clip((state-norm['state_mean'])/norm['state_scale'], -10., 10.)
        a = np.clip((options-norm['option_mean'])/norm['option_scale'], -10., 10.)
        st = torch.as_tensor(s, device=self.device)
        op = torch.as_tensor(a, device=self.device)
        prediction = torch.stack([model(st, op) for model in self.models])
        score, eligible = scores(prediction, self.pessimism, self.risk_gate)
        choice = int(score.argmax().item())
        if float(score[choice]) < self.threshold:
            choice = 0
        return choice, dict(selected=choice, selected_common=choice==count-1,
            relative_scores=score.cpu().tolist(),
            outcome_probability=prediction[..., :5].softmax(-1).mean(0).cpu().tolist(),
            risk_nonincreasing=eligible.cpu().tolist(),
            pessimism=self.pessimism, threshold=self.threshold, risk_gate=self.risk_gate,
            classes=['success','geometric_contact','timeout','conservative_flag','other'],
            device=self.device, hidden_truth_used=False)
