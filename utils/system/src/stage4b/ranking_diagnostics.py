"""Action sensitivity on grouped validation predictions; no test outcomes loaded."""
import json

import numpy as np

from .common import ROOT, save


def score(y):
    return .4 * y[:, :, 0] * (.4 * y[:, :, 1] + .6 * y[:, :, 2]) + 1.2 * y[:, :, 3]


def main():
    results = []
    for name in ['recourse', 'recourse_no_queue']:
        blob = np.load(ROOT / 'models' / name / 'validation_predictions.npz')
        prediction = blob['prediction'].reshape(-1, 6, 4)
        truth = blob['truth'].reshape(-1, 6, 4)
        expected = score(prediction)
        actual = score(truth)
        best = np.argmax(expected, axis=1)
        oracle = np.max(actual, axis=1)
        selected = np.where(np.max(expected, axis=1) - expected[:, 0] > .035, best, 0)
        masks = {'all': np.ones(len(truth), dtype=bool),
                 'task_spread_gt_002': np.ptp(truth[:, :, 3], axis=1) > .02,
                 'safety_labels_differ': np.any(np.ptp(truth[:, :, :3], axis=1) > 0, axis=1)}
        for subset, mask in masks.items():
            idx = np.flatnonzero(mask)
            assert len(idx)
            gains = actual[idx, selected[idx]] - actual[idx, 0]
            learned_delta = prediction[idx, 1:, 3] - prediction[idx, :1, 3]
            true_delta = truth[idx, 1:, 3] - truth[idx, :1, 3]
            results.append(dict(model=name, subset=subset, states=len(idx),
                classification_disagreement=np.mean(np.ptp(truth[idx, :, :3], axis=1), axis=0).tolist(),
                original_regret=float(np.mean(oracle[idx] - actual[idx, 0])),
                learned_unconditional_argmax_regret=float(np.mean(oracle[idx] - actual[idx, best[idx]])),
                gated_selection_regret=float(np.mean(oracle[idx] - actual[idx, selected[idx]])),
                gated_action_change_rate=float(np.mean(selected[idx] != 0)),
                gated_better_rate=float(np.mean(gains > 1e-6)),
                gated_worse_rate=float(np.mean(gains < -1e-6)),
                gated_mean_finite_score_gain=float(np.mean(gains)),
                candidate_task_difference_mae=float(np.mean(np.abs(learned_delta - true_delta))),
                candidate_task_difference_correlation=float(np.corrcoef(learned_delta.ravel(), true_delta.ravel())[0, 1]),
                ground_truth='finite lawful model labels only', test_outcomes_loaded=False))
    save(ROOT / 'validation_action_ranking.json', results)
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
