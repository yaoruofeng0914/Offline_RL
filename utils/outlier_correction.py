"""Training-time action and reward correction for the current UDT implementation."""

import numpy as np
import torch


@torch.no_grad()
def correct_outliers(config, data_info, data_dist, correct=False):
    """Use previous error statistics to select valid tokens. Labels only score detections."""
    valid = data_info["mask"].cpu().numpy() == 1
    corrections, metrics = {}, {}
    if correct:
        attacked = (data_info["attack_mask"].cpu().numpy().reshape(valid.shape) == 1) & valid
        attack_count = int(attacked.sum())

    for name, dist in zip(("actions", "rewards"), data_dist):
        if dist is None:
            continue
        predicted, target = data_info[name]
        errors = (predicted - target).square().sum(-1).cpu().numpy()
        if correct:
            deviation = np.abs(errors - dist.mean)
            # At zero variance the strict z-score test flags only nonzero deviations.
            unusual = deviation > 0 if dist.var == 0 else deviation / np.sqrt(dist.var) > dist.thershold
            rows, cols = np.nonzero(valid & unusual)
            i = torch.as_tensor(rows, device=predicted.device)
            j = torch.as_tensor(cols, device=predicted.device)
            corrections[name] = {
                "traj_indexs": data_info["traj_indexs"][i].tolist(),
                "time_steps": data_info["time_steps"][i, j].tolist(),
                "correct_data": predicted[i, j].cpu().numpy(),
            }
            count = len(rows)
            hits = int(attacked[rows, cols].sum())
            metrics.update({
                f"{name}/mean": dist.mean, f"{name}/var": dist.var,
                f"{name}/outlier_num": count, f"{name}/correct_num": hits,
                f"{name}/correct_precision": hits / count if count else 0.,
                f"{name}/correct_recall": hits / attack_count if attack_count else 0.,
            })
        if valid.any():
            dist.update(errors[valid])
    return corrections, metrics


def write_corrections(dataset, traj_indexs, time_steps, correct_data, correct_type, reward_scale):
    """Store predictions in raw trajectory units, preserving batch order for overlapping windows."""
    changed = set()
    for idx, step, value in zip(traj_indexs, time_steps, correct_data):
        if not (0 <= idx < len(dataset) and 0 <= step < len(dataset[idx][correct_type])):
            continue
        if correct_type == "rewards":
            # Both rewards and RTGs are scaled when sampling. Undo that scale exactly once.
            value = np.asarray(value).item() / reward_scale
            changed.add(idx)
        dataset[idx][correct_type][step] = value

    # SequenceDataset uses gamma=1. Refresh each changed trajectory once, including
    # the prefix before the sampled window, so later batches can use cached RTGs.
    for idx in changed:
        traj = dataset[idx]
        np.cumsum(traj["rewards"][::-1], axis=0, out=traj["returns"][::-1])
