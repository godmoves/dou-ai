"""Convert network outputs to environment actions."""
import numpy as np
from envs.env import Observation
from utils import const
from utils import flow_utils


@flow_utils.timer
def output2action(obs: Observation, agent2output: dict, cache: dict):
    """Convert network outputs to environment actions.

    Args:
        obs: env observation.
        agent2output: dict from agent to its network output.
        cache: a dict for convenient data transition.

    Returns:
        action: env action.
        agent2post: dict from agent to its post-processed outputs.
    """
    # TODO(zrj): to be implemented.
    import random

    action = random.choice(obs.infoset.legal_actions)

    agent = obs.infoset.player_position
    agent2post = {agent: np.asarray(0)}

    return action, agent2post
