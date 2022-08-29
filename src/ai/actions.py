"""Convert network outputs to environment actions."""
import numpy as np
from ai.features import CARD_LIST
from envs.sim_env import Observation
from utils import const
from utils import flow_utils


ACTION_CONFIG = {
    # NOTE: autoregressive order !
    # Format: {action_name: action_options}
    const.num: [0, 1, 2, 3, 4],
    const.card: CARD_LIST,
}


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

    agent = obs.infoset.player_position

    # action
    outputs = agent2output[agent]
    num_i = outputs[const.num][const.action].item()
    card_i = outputs[const.card][const.action].item()
    num = ACTION_CONFIG[const.num][num_i]
    card = ACTION_CONFIG[const.card][card_i]
    action = (num, card)

    # post_outputs
    agent2post = {}
    post_outputs = agent2post.setdefault(agent, {})
    post_outputs.setdefault(const.num, {})[const.valid] = np.asarray(1)
    post_outputs.setdefault(const.card, {})[const.valid] = np.asarray(int(num != 0))

    return action, agent2post
