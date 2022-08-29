"""Compute reward to guide RL training."""
from envs.sim_env import Observation
from utils import const
from utils import flow_utils
from utils.flow_utils import flow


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
    if winner:
        agent2reward = {
            const.landlord: 1,
            const.landlord_up: -0.5,
            const.landlord_down: -0.5,
        }
        if winner != const.landlord:
            agent2reward = {k: -v for k, v in agent2reward.items()}

        agent2done = {k: True for k in agent2reward}
        flow.print(flow_utils.merge_scalar({f"REWARD/{k}": v for k, v in agent2reward.items()}), to_master=True)
    else:
        agent = obs.infoset.player_position
        agent2reward = {agent: 0}
        agent2done = {k: False for k in agent2reward}

    return agent2reward, agent2done
