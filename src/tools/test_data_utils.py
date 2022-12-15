import os
import json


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


def transforme_obs(obs_info):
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
        "level": 7,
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
        res += str(input) + ","
    return res[:-1]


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