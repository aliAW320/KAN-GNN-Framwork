"""Missing-label-aware losses and dependency-free, tie-correct ROC-AUC."""
import numpy as np
import torch
from torch.nn import functional as F


def masked_loss(predictions, targets, kind):
    observed = torch.isfinite(targets)
    if not observed.any():
        return None
    p, y = predictions[observed], targets[observed]
    return F.binary_cross_entropy_with_logits(p, y) if kind == "classification" else F.mse_loss(p, y)


def binary_auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive = labels == 1
    npos, nneg = int(positive.sum()), int((labels == 0).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[positive].sum() - npos*(npos+1)/2) / (npos*nneg))


AUC_LAYOUT_TOLERANCE = 0.01


def score_predictions(predictions, targets, kind, check_auc=False):
    p = predictions.detach().cpu().numpy()
    y = targets.detach().cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite model predictions")
    scores = []
    collapsed = []
    for task in range(y.shape[1]):
        mask = np.isfinite(y[:, task])
        if not mask.any():
            scores.append(None)
        elif kind == "classification":
            logits = p[mask, task]
            score = binary_auc(y[mask, task], logits)
            if check_auc and score is not None:
                tolerance = 1e-6 + 32 * np.finfo(p.dtype).eps * np.max(np.abs(logits))
                if np.ptp(logits) <= tolerance:
                    collapsed.append(task)
            scores.append(score)
        else:
            scores.append(float(np.abs(p[mask, task] - y[mask, task]).mean()))
    valid = [x for x in scores if x is not None]
    result = {"score": float(np.mean(valid)) if valid else None,
              "metric": "roc_auc" if kind == "classification" else "mae",
              "valid_tasks": len(valid), "per_task": scores}
    if check_auc and kind == "classification":
        result["near_constant_tasks"] = collapsed
    return result


def check_auc_layout(primary, alternate):
    """Replace numerically unreliable task ranks by ties, retaining the task denominator."""
    collapsed = set(primary["near_constant_tasks"]) | set(alternate["near_constant_tasks"])
    unstable = {index for index, (first, second) in enumerate(
        zip(primary["per_task"], alternate["per_task"], strict=True))
        if first is not None and (second is None or abs(first - second) > AUC_LAYOUT_TOLERANCE)}
    flagged = collapsed | unstable
    values = [0.5 if index in flagged and value is not None else value
              for index, value in enumerate(primary["per_task"])]
    stable_tasks = sum(value is not None and index not in flagged
                       for index, value in enumerate(primary["per_task"]))
    observed = [value for value in values if value is not None]
    return {**primary, "score": float(np.mean(observed)) if stable_tasks else None,
            "per_task": values, "stable_tasks": stable_tasks,
            "near_constant_tasks": sorted(collapsed), "layout_sensitive_tasks": sorted(unstable)}
