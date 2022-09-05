"""Convert environment observation to network inputs."""
import collections

import numpy as np
from envs.game import EnvCard2RealCard
from envs.sim_env import Observation
from utils import const
from utils import flow_utils
from utils import math_utils


FEATURE_CONFIG = {
    # Format: feature_name, feature_dim
    const.cards: 33,
    const.players: 41,
    const.common: 2,
}


CARD_LIST = sorted(list(EnvCard2RealCard.keys()))


def one_hot(value, v_range: "list|tuple|range", other: bool = False):
    vector = [0] * (len(v_range) + int(other))
    vector[-1 if (value not in v_range and other) else v_range.index(value)] = 1
    return vector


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

    from envs.move_generator import MovesGener
    from envs.move_detector import get_move_type

    gen = MovesGener(obs.infoset.player_hand_cards)
    solo_chain = set(sum(gen.gen_type_8_serial_single(5), []))
    pair_chain = set(sum(gen.gen_type_9_serial_pair(3), []))
    trio_chain = set(sum(gen.gen_type_10_serial_triple(2), []))
    rocket = bool(gen.gen_type_5_king_bomb())
    boss = not sum(obs.infoset.last_two_moves, [])

    hand_counter = collections.Counter(obs.infoset.player_hand_cards)
    history_counter = collections.Counter(sum(obs.infoset.card_play_action_seq, []))
    selected_counter = collections.Counter(obs.selected)

    cards = []
    for card in CARD_LIST:
        cards.append(
            [
                *one_hot(card, CARD_LIST),
                *one_hot(hand_counter[card], range(5)),
                *one_hot(history_counter[card], range(5)),
                *one_hot(selected_counter[card], range(5)),
                card in solo_chain,
                card in pair_chain,
                card in trio_chain,
                # TODO(zrj): three_landlord_card, color, whose move
            ]
        )

    players = []
    positions = (const.landlord, const.landlord_down, const.landlord_up)
    for i in range(3):
        position = positions[(positions.index(agent) + i) % 3]
        last_move = obs.infoset.last_move_dict[position]
        players.append(
            [
                *one_hot(i, range(3)),  # player: 0 - self, 1 - self_down, 2 - self_up
                *one_hot(position, positions),
                *one_hot(obs.infoset.num_cards_left_dict[position], range(1, 21)),
                *one_hot(get_move_type(last_move)["type"], range(15)),
            ]
        )

    common = [
        [
            rocket,
            boss,
            # TODO(zrj): whether there's chain, boom, etc.
        ]
    ]

    # mask
    from ai.actions import ACTION_CONFIG

    mask = np.zeros([len(action_options) for action_options in ACTION_CONFIG.values()])
    for num, card in obs.legal_actions:
        mask[ACTION_CONFIG[const.num].index(num)][ACTION_CONFIG[const.card].index(card)] = 1

    return {
        agent: math_utils.deep_numpy(
            {
                const.cards: cards,
                const.players: players,
                const.common: common,
                const.mask: mask,
            },
            dtype=np.float32,
        )
    }
