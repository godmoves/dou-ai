import numpy as np
import torch


try:
    import horovod.torch as hvd
except ImportError:
    from utils.mock_api.hvd import hvd


class Lambda(torch.nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


def to_tensor(obj, cuda=True):
    if isinstance(obj, list) or isinstance(obj, tuple):
        return type(obj)(to_tensor(o, cuda=cuda) for o in obj)
    elif isinstance(obj, dict):
        return {k: to_tensor(v, cuda=cuda) for k, v in obj.items()}
    elif isinstance(obj, np.ndarray):
        return to_tensor(torch.as_tensor(obj), cuda=cuda)
    else:
        return to_cuda(obj) if cuda else obj


def to_cuda(obj):
    assert isinstance(obj, torch.Tensor) or isinstance(obj, torch.nn.Module)
    return obj.cuda() if torch.cuda.is_available() else obj


def mask_prob(prob, mask):
    prob = (prob + 1e-10) * mask  # NOTE: 以防mask=1的概率全为0，以致后续变为均匀分布，以致会sample到mask=0的值
    prob = prob + prob.eq(0).all(-1, keepdim=True)  # NOTE: 如果概率全为0（对应mask全为0的情况），则将prob改为均匀分布
    return prob / prob.sum(-1, keepdim=True)


def reshape_prob(prob, temperature):
    logit = (prob + 1e-10).log()  # NOTE: 确保对数运算的真数大于0
    logit = logit / temperature
    return torch.softmax(logit, -1)


########### dynamic lr ###########
class LRModifier:
    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer
        self.lr = self.optimizer.param_groups[0]["lr"]

    def modify(self, lr):
        if lr != self.lr:
            print(f"change lr from {self.lr} to {lr}")
            self.optimizer.param_groups[0]["lr"] = lr
            self.lr = lr
