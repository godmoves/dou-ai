"""Convert network outputs to environment actions."""
import numpy as np
from ai.features import CARD_LIST
from envs.sim_env import Observation
from utils import const
from utils import flow_utils


BID_ACTION_CONFIG = {
    # Format: {action_name: action_options}
    const.bid: [0, 1, 2, 3],
}

PLAY_ACTION_CONFIG = {
    # NOTE: autoregressive order !
    # Format: {action_name: action_options}
    const.num: [0, 1, 2, 3, 4],
    const.card: CARD_LIST,
}


def _bid_output2action(obs, agent2output, cache):
    agent_order = obs.infoset.player_order

    # action
    outputs = agent2output[agent_order]
    value = outputs[const.value].item()

    bid = outputs[const.bid][const.action].item()
    action = (bid, value)

    # post_outputs
    agent2post = {}
    post_outputs = agent2post.setdefault(agent_order, {})
    post_outputs.setdefault(const.bid, {})[const.valid] = np.asarray(1)
    post_outputs.setdefault(const.num, {})[const.valid] = np.asarray(0)
    post_outputs.setdefault(const.card, {})[const.valid] = np.asarray(0)

    # summary
    legal_bids = len(obs.sim_obs.legal_actions)
    flow_utils.merge_scalar(
        {
            f"ACTION/legal_bids": legal_bids,
            **{f"ACTION/bid/{b}": int(b == bid) for b in BID_ACTION_CONFIG[const.bid]}
        }
    )

    return action, agent2post


def _play_output2action(obs, agent2output, cache):
    agent_order = obs.infoset.player_order

    # action
    outputs = agent2output[agent_order]
    value = outputs[const.value].item()

    num_i = outputs[const.num][const.action].item()
    card_i = outputs[const.card][const.action].item()
    num = PLAY_ACTION_CONFIG[const.num][num_i]
    card = PLAY_ACTION_CONFIG[const.card][card_i]
    action = ((num, card), value)

    # post_outputs
    agent2post = {}
    post_outputs = agent2post.setdefault(agent_order, {})
    post_outputs.setdefault(const.bid, {})[const.valid] = np.asarray(0)
    post_outputs.setdefault(const.num, {})[const.valid] = np.asarray(1)
    post_outputs.setdefault(const.card, {})[const.valid] = np.asarray(int(num != 0))

    # summary
    legal_nums = len(set([n for n, c in obs.sim_obs.legal_actions]))
    legal_cards = len(set([c for n, c in obs.sim_obs.legal_actions if n == num]))
    flow_utils.merge_scalar(
        {
            f"ACTION/legal_nums": legal_nums,
            f"ACTION/legal_cards": legal_cards,
            **{f"ACTION/num/{n}": int(n == num) for n in PLAY_ACTION_CONFIG[const.num]},
            **{f"ACTION/card/{c}": int(c == card) for c in PLAY_ACTION_CONFIG[const.card]},
        }
    )

    return action, agent2post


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

    if obs.infoset.is_bid_phase:
        action, agent2post = _bid_output2action(obs, agent2output, cache)
    else:
        action, agent2post = _play_output2action(obs, agent2output, cache)

    return action, agent2post
