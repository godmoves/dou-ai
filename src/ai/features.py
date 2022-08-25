"""Convert environment observation to network inputs."""
import numpy as np
from envs.env import Observation
from envs.game import EnvCard2RealCard
from utils import const
from utils import flow_utils
from utils import math_utils


@flow_utils.timer
def obs2input(obs: Observation, cache: dict):
    """Convert environment observation to network inputs.

    Args:
        obs: env observation.
        cache: a dict for convenient data transition.

    Returns:
        a dict from agent to its network inputs.
    """
    agent = obs.infoset.player_position
    card_enum = sorted(list(EnvCard2RealCard.keys()))
    hand_card_num = [obs.infoset.all_handcards[agent].count(card) for card in card_enum]
    hand_cards = [[1] * n + [0] * (4 - n) for n in hand_card_num]
    return {
        agent: math_utils.deep_numpy(
            {
                const.hand_cards: hand_cards,
            }
        )
    }
