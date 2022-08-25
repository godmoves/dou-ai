"""A neural network mapping state to action and value."""
import torch
from torch.distributions import Categorical
from utils import const
from utils import torch_utils


# TODO(zrj) to be implemented.
class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, obs, outputs_b=None):
        return {}
