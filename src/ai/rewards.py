"""Compute reward to guide RL training."""
from envs.sim_env import Observation
from utils import const
from utils import flow_utils
from configs import config


@flow_utils.timer
def obs2reward_done(obs: Observation, cache: dict):
    """Compute reward for RL training.

    Args:
        obs: env observation.
        cache: a dict for convenient data transition.

    Returns:
        agent2reward: dict from agent to its reward.
        agent2done: dict from agent to whether it has done.
    """
    winner = obs.winner
    if winner == const.draw:
        agent2reward = {
            const.first: 0,
            const.second: 0,
            const.third: 0,
        }
        agent2done = {k: True for k in agent2reward}
        flow_utils.merge_scalar({f"REWARD/{k}": v for k, v in agent2reward.items()})
    elif winner:
        reward_type = config.exp_config.reward_type

        if reward_type == const.wp:
            base_score = 1 if winner == const.landlord else -1
        elif reward_type == const.adp:
            base_score = obs.landlord_score
        else:
            raise ValueError("Invalid reward type: {}".format(reward_type))

        agent2reward = {
            const.landlord: 1.0 * base_score,
            const.landlord_up: -0.5 * base_score,
            const.landlord_down: -0.5 * base_score,
        }

        # Map positon to order to match agent name.
        agent2reward = {obs.infoset.player_position_to_order[k]: v for k, v in agent2reward.items()}

        agent2done = {k: True for k in agent2reward}
        flow_utils.merge_scalar({f"REWARD/{k}": v for k, v in agent2reward.items()})
    else:
        agent_order = obs.infoset.player_order
        agent2reward = {agent_order: 0}
        agent2done = {k: False for k in agent2reward}

    return agent2reward, agent2done
