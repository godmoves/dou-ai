import itertools

# global parameters
MIN_SINGLE_CARDS = 5
MIN_PAIRS = 3
MIN_TRIPLES = 2

# action types
TYPE_0_PASS = 0
TYPE_1_SINGLE = 1
TYPE_2_PAIR = 2
TYPE_3_TRIPLE = 3
TYPE_4_BOMB = 4
TYPE_5_KING_BOMB = 5
TYPE_6_3_1 = 6
TYPE_7_3_2 = 7
TYPE_8_SERIAL_SINGLE = 8
TYPE_9_SERIAL_PAIR = 9
TYPE_10_SERIAL_TRIPLE = 10
TYPE_11_SERIAL_3_1 = 11
TYPE_12_SERIAL_3_2 = 12
TYPE_13_4_2 = 13
TYPE_14_4_22 = 14
TYPE_15_WRONG = 15

# action types dict
action_type_dict = {
    "TYPE_0_PASS": 0,
    "TYPE_1_SINGLE": 1,
    "TYPE_2_PAIR": 2,
    "TYPE_3_TRIPLE": 3,
    "TYPE_4_BOMB": 4,
    "TYPE_5_KING_BOMB": 5,
    "TYPE_6_3_1": 6,
    "TYPE_7_3_2": 7,
    "TYPE_8_SERIAL_SINGLE": 8,
    "TYPE_9_SERIAL_PAIR": 9,
    "TYPE_10_SERIAL_TRIPLE": 10,
    "TYPE_11_SERIAL_3_1": 11,
    "TYPE_12_SERIAL_3_2": 12,
    "TYPE_13_4_2": 13,
    "TYPE_14_4_22": 14,
    "TYPE_15_WRONG": 15,
}


EnvCard2RealCard = {
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
    17: "2",
    20: "X",
    30: "D",
}


RealCard2EnvCard = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 17,
    "X": 20,
    "D": 30,
}


# This order is used in the dmeo page.
COLOR_ORDER = "SCHD"


def select(cards, num):
    # return all possible results of selecting num cards from cards list
    return [list(i) for i in itertools.combinations(cards, num)]


def convert_replay_card(card, color):
    """Convert card with rank only to card with rank and suit."""
    card = EnvCard2RealCard[card].replace("X", "BJ").replace("D", "RJ")
    if len(card) == 1:
        card = COLOR_ORDER[color] + card
    return card


def rm_repeat(moves):
    """Remove duplicate moves."""
    moves = [tuple(m) for m in moves]
    moves = [list(m) for m in set(moves)]
    moves = sorted(moves, key=lambda m: len(m))
    return moves


def is_bomb(action):
    """Check if the action is bomb or rocket."""
    action = sorted(action)
    # Rocket, e.g. black and red joker.
    if action == [20, 30]:
        return True
    # Bomb, e.g. four cards with the same rank.
    return len(action) == 4 and len(set(action)) == 1
