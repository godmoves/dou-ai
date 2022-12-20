import os
import json


from envs.game import GameEnv
from envs.game import InfoSet
from envs.game_utils import RealCard2EnvCard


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


pos_map = {0: "landlord", 1: "landlord_down", 2: "landlord_up"}
order_map = {0: "first", 1: "second", 2: "third"}


def _parse_bid(bid_action_seq):
    max_bid = max(bid_action_seq) if bid_action_seq else 0
    bid_over = len(bid_action_seq) == 3 or max_bid == 3

    bid_score_dict = {
        "first": -1,
        "second": -1,
        "third": -1,
        "landlord": -1,
        "landlord_up": -1,
        "landlord_down": -1,
    }

    player_position_to_order = {
        "landlord": None,
        "landlord_up": None,
        "landlord_down": None,
    }

    for i, b in enumerate(bid_action_seq):
        order = order_map[i]
        bid_score_dict[order] = b

    if bid_over:
        max_bid = max(bid_action_seq)
        landlord_order = bid_action_seq.index(max_bid)
        landlord_down_order = (landlord_order + 1) % 3
        landlord_up_order = (landlord_order + 2) % 3
        bid_score_dict["landlord"] = bid_action_seq[landlord_order]
        if landlord_down_order < len(bid_action_seq):
            bid_score_dict["landlord_down"] = bid_action_seq[landlord_down_order]
        if landlord_up_order < len(bid_action_seq):
            bid_score_dict["landlord_up"] = bid_action_seq[landlord_up_order]

        player_position_to_order["landlord"] = order_map[landlord_order]
        player_position_to_order["landlord_down"] = order_map[landlord_down_order]
        player_position_to_order["landlord_up"] = order_map[landlord_up_order]

    return bid_score_dict, player_position_to_order


def parse_infoset():
    request = {}  # Need TO ADD!
    # is_bid_phase
    is_bid_phase = int(request["is_bid_phase"])

    # player_position
    player_position = request["player_position"]

    if is_bid_phase:
        player_position = request["player_order"]
    player_position = int(player_position)

    if is_bid_phase:
        infoset_player_position = order_map[player_position]
    else:
        infoset_player_position = pos_map[player_position]

    # player_hand_cards
    player_hand_cards = [RealCard2EnvCard[c] for c in request["player_hand_cards"]]

    # num_cards_left_dict
    num_cards_left = [
        int(request["num_cards_left_landlord"]),
        int(request["num_cards_left_landlord_down"]),
        int(request["num_cards_left_landlord_up"]),
    ]
    

    if is_bid_phase:
        num_cards_left_dict = {p: 17 for p in ["first", "second", "third"]}
    else:
        num_cards_left_dict = {pos_map[i]: num_cards_left[i] for i in range(3)}

    # three_landlord_cards
    if is_bid_phase:
        three_landlord_cards = []
    else:
        three_landlord_cards = [RealCard2EnvCard[c] for c in request["three_landlord_cards"]]
    
    # card_play_action_seq
    if request["card_play_action_seq"] == "":
        card_play_action_seq = []
    else:
        card_play_action_seq = [
            [RealCard2EnvCard[c] for c in cards]
            for cards in request["card_play_action_seq"].split(",")
        ]

    # other_hand_cards
    other_hand_cards = [RealCard2EnvCard[c] for c in request["other_hand_cards"]]
    if is_bid_phase:
        other_hand_cards += [RealCard2EnvCard[c] for c in request["three_landlord_cards"]]

    # last_two_moves
    last_two_moves = card_play_action_seq[-2:]
    while len(last_two_moves) < 2:
        last_two_moves.insert(0, [])

    # last_move_dict
    last_move_dict = {
        "landlord": [],
        "landlord_down": [],
        "landlord_up": [],
    }
    last_move_dict[pos_map[(player_position + 2) % 3]] = last_two_moves[-1]
    last_move_dict[pos_map[(player_position + 1) % 3]] = last_two_moves[-2]
    if len(card_play_action_seq) >= 3:
        last_move_dict[pos_map[player_position]] = card_play_action_seq[-3]
    if is_bid_phase:
        for pos in ["first", "second", "third"]:
            last_move_dict[pos] = []

    last_move_landlord = sorted([RealCard2EnvCard[c] for c in request["last_move_landlord"]])
    last_move_landlord_down = sorted([RealCard2EnvCard[c] for c in request["last_move_landlord_down"]])
    last_move_landlord_up = sorted([RealCard2EnvCard[c] for c in request["last_move_landlord_up"]])
    
    # played_cards
    played_cards = {}
    for pos in ["landlord", "landlord_up", "landlord_down"]:
        cards = [RealCard2EnvCard[c] for c in request[f"played_cards_{pos}"]]
        played_cards[pos] = cards
    if is_bid_phase:
        for pos in ["first", "second", "third"]:
            played_cards[pos] = []

    # bomb_num
    bomb_num = int(request["bomb_num"])

    # bid_action_seq
    bid_action_seq = request["bid_action_seq"]
    if not bid_action_seq:
        bid_action_seq = []
        max_bid = 0
    else:
        bid_action_seq = list(map(int, bid_action_seq.split(",")))
        max_bid = max(bid_action_seq)
    # TODO(pwj): fix different bid type.
    if len(bid_action_seq) == 4:
        if bid_action_seq[-1] != 0:
            last_bid = bid_action_seq[-1]
            for i in range(3):
                if bid_action_seq[i] > 0:
                    bid_action_seq[i] = last_bid
                    break
        bid_action_seq = bid_action_seq[:-1]
    

    # bid_score_dict
    # player_position_to_order
    bid_score_dict, player_position_to_order = _parse_bid(bid_action_seq)

    # player_order
    player_order = request["player_order"]
    if player_order:
        player_order = player_order
    else:
        player_order = infoset_player_position

    # legal_actions
    rival_move = []
    if len(card_play_action_seq) != 0:
        if len(card_play_action_seq[-1]) == 0:
            rival_move = card_play_action_seq[-2]
        else:
            rival_move = card_play_action_seq[-1]
    if is_bid_phase:
        legal_actions = [[0]] + [[i] for i in range(1, 4) if i > max_bid]
    else:
        legal_actions = GameEnv.get_legal_card_play_actions_static(player_hand_cards, rival_move)

    # InfoSet
    info_set = InfoSet(player_position=infoset_player_position)
    info_set.player_hand_cards = player_hand_cards
    info_set.num_cards_left_dict = num_cards_left_dict
    info_set.three_landlord_cards = three_landlord_cards
    info_set.card_play_action_seq = card_play_action_seq
    info_set.other_hand_cards = other_hand_cards
    info_set.legal_actions = legal_actions
    info_set.last_two_moves = last_two_moves
    info_set.last_move_dict = last_move_dict
    info_set.played_cards = played_cards
    info_set.bomb_num = bomb_num
    info_set.bid_action_seq = bid_action_seq
    info_set.is_bid_phase = is_bid_phase
    info_set.bid_score_dict = bid_score_dict
    info_set.player_order = player_order
    info_set.player_position_to_order = player_position_to_order

    return info_set
    

def transforme_obs(obs_info, level):
    for id in ["landlord", "landlord_down", "landlord_up"]:
        if id not in obs_info.last_move_dict:
            obs_info.last_move_dict[id] = []
        if id not in obs_info.num_cards_left_dict:
            obs_info.num_cards_left_dict[id] = 17
        if id not in obs_info.played_cards:
            obs_info.played_cards[id] = []
    if obs_info.is_bid_phase:
        pos = ["first", "second", "third"]
    else:
        pos = ["landlord", "landlord_down", "landlord_up"]
        
    res = {
        "bid_action_seq": list2str(obs_info.bid_action_seq, True),
        "bomb_num": str(obs_info.bomb_num),
        "card_play_action_seq": list2str([list2cards(card_play, False) for card_play in obs_info.card_play_action_seq], False),
        "is_bid_phase": str(int(obs_info.is_bid_phase)),
        "last_move_landlord": list2cards(obs_info.last_move_dict["landlord"], False),
        "last_move_landlord_down": list2cards(obs_info.last_move_dict["landlord_down"], False),
        "last_move_landlord_up": list2cards(obs_info.last_move_dict["landlord_up"], False),
        "num_cards_left_landlord": str(obs_info.num_cards_left_dict["landlord"]),
        "num_cards_left_landlord_down": str(obs_info.num_cards_left_dict["landlord_down"]),
        "num_cards_left_landlord_up": str(obs_info.num_cards_left_dict["landlord_up"]),
        "other_hand_cards": list2cards(sorted(obs_info.other_hand_cards), False),
        "played_cards_landlord": list2cards(obs_info.played_cards["landlord"], False),
        "played_cards_landlord_down": list2cards(obs_info.played_cards["landlord_down"], False),
        "played_cards_landlord_up": list2cards(obs_info.played_cards["landlord_up"], False),
        "player_hand_cards": list2cards(obs_info.player_hand_cards, False),
        "player_id": "1",
        "player_order": str(obs_info.player_order),
        "player_position": str(pos.index(obs_info.player_position)),
        "three_landlord_cards": list2cards(obs_info.three_landlord_cards, False),
        "battle_id": "xxx",
        "step_id": 0,
        "deal_type": "random",
        "level": level,
    }
    return res


def transforme_legal_action(legal_action_lists, is_phase):
    res = []
    if len(legal_action_lists) == 1:
        res.append("pass")
    else:
        for legal_action in legal_action_lists:
            res.append(list2cards(legal_action, is_phase))
    return {"legal_actions": list2str(res, is_phase)}


def transforme_input(obs):
    res = {}
    res['cards'] = list(map(int, obs['cards'].flatten().tolist()))
    res['players'] = list(map(int, obs['players'].flatten().tolist()))
    res['common'] = list(map(int, obs['common'].flatten().tolist()))
    res['bid_mask'] = list(map(int, obs['bid_mask'].flatten().tolist()))
    res['play_mask'] = list(map(int, obs['play_mask'].flatten().tolist()))
    return res


def transforme_output(output):
    res = {}
    res['value'] = [float(output['value'])]
    res['bid_logits'] = list(map(float, output['bid']['logits'].flatten().tolist()))
    res['bid_action'] = int(output['bid']['action'])
    res['num_logits'] = list(map(float, output['num']['logits'].flatten().tolist()))
    res['num_action'] = int(output['num']['action'])
    res['card_logits'] = list(map(float, output['card']['logits'].flatten().tolist()))
    res['card_action'] = int(output['card']['action'])
    return res

def transforme_action_out(selected, value, is_phase):
    res = {
        "status": 0,
        "message": "success",
        "result": {list2cards(selected, is_phase): str(value)},
        "win_rates": {"0": str(value)},
        "values": {"0": str(value)},
        "battle_id": "xxx",
        "step_id": 0
    }
    return res


def list2str(input_list, is_phase):
    assert isinstance(input_list, list), f"input type {type(input_list)} is not a List!"
    res = ""
    if len(input_list) == 0: return res
    for input in input_list:
        str_input = str(input)
        if len(str_input) != 0:
            res += str_input if res == "" else "," + str_input
        else:
            assert len(str_input) == 0, "input Value Error."
            res += ","
    if isinstance(input_list[0], str):
        assert res.split(",") == input_list, "Error for Convert!"
    elif isinstance(input_list[0], int):
        str_input_list = [str(item) for item in input_list]
        assert str_input_list == res.split(","), "Error for Convert!"
    return res


def list2cards(input_list, is_phase):
    assert isinstance(input_list, list), f"input type {type(input_list)} is not a List!"
    res = ""
    if len(input_list) == 0: return res
    for input in input_list:
        if is_phase:
            res += str(input)
        else:
            res += EnvCard2RealCard[input]
    return res


def dump_json_data(data, file_name):
    assert type(file_name) == str, "file_path must be a string."
    assert file_name.endswith('.json'), "file_path must endswith '.json'."
    current_path = os.path.abspath(os.path.dirname(__file__))
    file_path = os.path.join(current_path, file_name)
    if not os.path.exists(file_path):
        os.system(f"touch {file_path}")
    with open(file_path, 'a') as json_file:
        json.dump(data, json_file, ensure_ascii=False, indent=None)
        json_file.write("\n")