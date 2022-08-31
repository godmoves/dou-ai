import numpy as np
import torch


def unsqueeze(obs):
    if isinstance(obs, dict):
        return {k: unsqueeze(v) for k, v in obs.items()}
    return obs[np.newaxis, ...]


def squeeze(action):
    if isinstance(action, dict):
        return {k: squeeze(v) for k, v in action.items()}
    return np.squeeze(action, axis=0)


def to_batch(values: "list|tuple"):
    if isinstance(values[0], dict):
        return {k: to_batch([value[k] for value in values]) for k in values[0]}
    else:
        return np.stack(values)


def deep_numpy(data, dtype=None):
    if isinstance(data, dict):
        return {k: deep_numpy(v, dtype) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    else:
        return np.asarray(data, dtype=dtype)
