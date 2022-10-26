"""Convert environment observation to network inputs."""
import collections

import numpy as np

from envs.move_generator import MovesGener
from envs.move_detector import get_move_type
from envs.game_utils import EnvCard2RealCard
from envs.sim_env import Observation
from utils import const
from utils import flow_utils
from utils import math_utils


FEATURE_CONFIG = {
    # Format: feature_name, feature_dim
    const.cards: 57,
    const.players: 49,
    const.common: 8,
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
    orders = [const.first, const.second, const.third]
    roles = [const.landlord, const.landlord_down, const.landlord_up]
    all_positions = tuple(orders + roles)
    if obs.infoset.is_bid_phase:
        positions = tuple(orders)
    else:
        positions = tuple(roles)

    agent = obs.infoset.player_position
    agent_up = positions[(positions.index(agent) - 1) % 3]
    agent_down = positions[(positions.index(agent) + 1) % 3]

    gen = MovesGener(obs.infoset.player_hand_cards)
    solo_chain = set(sum(gen.gen_type_8_serial_single(5), []))
    pair_chain = set(sum(gen.gen_type_9_serial_pair(3), []))
    trio_chain = set(sum(gen.gen_type_10_serial_triple(2), []))
    boom = set(sum(gen.gen_type_4_bomb(), []))
    rocket = bool(gen.gen_type_5_king_bomb())
    boss = not sum(obs.infoset.last_two_moves, [])

    hand_counter = collections.Counter(obs.infoset.player_hand_cards)
    selected_counter = collections.Counter(obs.sim_obs.selected)
    my_history_counter = collections.Counter(obs.infoset.played_cards[agent])
    up_history_counter = collections.Counter(obs.infoset.played_cards[agent_up])
    down_history_counter = collections.Counter(obs.infoset.played_cards[agent_down])
    up_last_move_counter = collections.Counter(obs.infoset.last_move_dict[agent_up])
    down_last_move_counter = collections.Counter(obs.infoset.last_move_dict[agent_down])
    three_landlord_card_left_counter = collections.Counter(obs.infoset.three_landlord_cards)

    cards = []
    for card in CARD_LIST:
        cards.append(
            [
                # basic
                *one_hot(card, CARD_LIST),
                *one_hot(hand_counter[card], range(5)),
                *one_hot(selected_counter[card], range(5)),
                # history (sum)
                *one_hot(my_history_counter[card], range(5)),
                *one_hot(up_history_counter[card], range(5)),
                *one_hot(down_history_counter[card], range(5)),
                # last move (very short-term memory) TODO(zrj): long-term memory
                *one_hot(up_last_move_counter[card], range(5)),
                *one_hot(down_last_move_counter[card], range(5)),
                # helper
                card in solo_chain,
                card in pair_chain,
                card in trio_chain,
                # TODO(zrj): three_landlord_card, color
                *one_hot(three_landlord_card_left_counter[card], range(4)),
            ]
        )

    players = []
    for i, position in enumerate((agent, agent_up, agent_down)):
        num_cards_left = obs.infoset.num_cards_left_dict[position]
        last_move = obs.infoset.last_move_dict[position]
        bid_score = obs.infoset.bid_score_dict[position]
        players.append(
            [
                # player relative position
                *one_hot(i, range(3)),
                # player game positon (first/second/third or landlord/_up/_down)
                *one_hot(position, all_positions),
                # num of cards left
                *one_hot(num_cards_left, range(1, 21)),
                # type of last_move
                *one_hot(get_move_type(last_move)["type"], range(15)),
                # last bid score, -1 for not bid
                *one_hot(bid_score, range(-1, 4)),
            ]
        )

    max_bid_score = max(obs.infoset.bid_action_seq) if obs.infoset.bid_action_seq else -1
    common = [
        [
            # helper
            boss,
            rocket,
            len(boom),
            *one_hot(max_bid_score, range(-1, 4))
        ]
    ]

    # Valid action mask.
    from ai.actions import PLAY_ACTION_CONFIG
    from ai.actions import BID_ACTION_CONFIG

    bid_mask = np.zeros([len(action_options) for action_options in BID_ACTION_CONFIG.values()])
    play_mask = np.zeros([len(action_options) for action_options in PLAY_ACTION_CONFIG.values()])
    if obs.infoset.is_bid_phase:
        for bid in obs.sim_obs.legal_actions:
            bid_mask[bid] = 1
    else:
        for num, card in obs.sim_obs.legal_actions:
            play_mask[PLAY_ACTION_CONFIG[const.num].index(num)][PLAY_ACTION_CONFIG[const.card].index(card)] = 1

    features = {
        const.cards: cards,
        const.players: players,
        const.common: common,
        const.bid_mask: bid_mask,
        const.play_mask: play_mask,
    }

    agent_order = obs.infoset.player_order
    return {agent_order: math_utils.deep_numpy(features, dtype=np.float32)}
