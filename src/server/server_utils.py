import copy
import time
import pickle
import numpy as np
import threading

from envs.game import InfoSet
from configs import OnlineConfig
from evaluations.local_agent import LocalAgent
from evaluations.local_mask_agent import LocalMaskAgent

config = OnlineConfig().config["config"]
players = {
    "adp": LocalAgent(config["adp_model_path"]),
    "adp_lv7": LocalAgent(config["adp_lv7_model_path"]),
    "adp_lv6": LocalAgent(config["adp_lv6_model_path"]),
    "adp_lv5": LocalAgent(config["adp_lv5_model_path"]),
    "adp_lv4": LocalAgent(config["adp_lv4_model_path"]),
    "adp_lv3": LocalAgent(config["adp_lv3_model_path"]),
    "adp_lv2": LocalMaskAgent(config["adp_lv2_model_path"]),
    "adp_lv1": LocalMaskAgent(config["adp_lv1_model_path"]),
    "adp_lv0": LocalMaskAgent(config["adp_lv0_model_path"]),
    "adp_cut": LocalAgent(config["adp_cut_model_path"]),
}

deck = []
for i in range(3, 15):
    deck.extend([i for _ in range(4)])
deck.extend([17 for _ in range(4)])
deck.extend([20, 30])

lock = threading.Lock()

def _card_2_init_infoset(card_dict):
    # InfoSet
    info_set = InfoSet(player_position="first")
    info_set.player_hand_cards = card_dict["first"]
    info_set.num_cards_left_dict = {order: 17 for order in ["first", "second", "third"]}
    info_set.three_landlord_cards = []
    info_set.card_play_action_seq = []
    info_set.other_hand_cards = card_dict["second"] + card_dict["third"] + card_dict["three_landlord_cards"]
    info_set.legal_actions = [[0], [1], [2], [3]]
    info_set.last_move = []
    info_set.last_two_moves = [[], []]
    info_set.last_move_dict = {
        "first": [],
        "second": [],
        "third": []
    }
    info_set.played_cards = {
        "first": [],
        "second": [],
        "third": []
    }
    info_set.bomb_num = 0
    info_set.bid_action_seq = []
    info_set.is_bid_phase = 1
    info_set.bid_score_dict = {
        "first": -1,
        "second": -1,
        "third": -1,
        "landlord": -1,
        "landlord_up": -1,
        "landlord_down": -1
    }
    info_set.player_order = "first"
    info_set.player_position_to_order = {
        "landlord": None,
        "landlord_up": None,
        "landlord_down": None
    }
    return info_set


# buffer of card_play_data.
def obtain_deck_info(request_agent_level):
    card_play_data = {}
    # while True:
    _deck = deck.copy()
    np.random.shuffle(_deck)
    card_play_data = {
        "first": _deck[3:20],
        "second": _deck[20:37],
        "third": _deck[37:54],
        "three_landlord_cards": _deck[0:3],
    }

    for key in card_play_data:
        card_play_data[key].sort(reverse=True)
    
    info_set = _card_2_init_infoset(card_play_data)

    _, value = players["adp_lv" + str(request_agent_level)].act(info_set)
    pre_winrate = (np.clip(value, -1, None) + 1) / 2
    pre_winrate = np.clip(pre_winrate, 0.3, 0.999999)
    return card_play_data, pre_winrate


card_play_data_bucket = {i: [] for i in range(3, 10)}
card_play_data_bucket_levels = {i: copy.deepcopy(card_play_data_bucket) for i in range(1, 8)}
card_data_buffer_size = 100

with open(OnlineConfig().config["data"]['card_play_data_bucket'], "rb") as f:
    card_play_data_bucket_levels = pickle.load(f)

def fill_card_bucket(request_winrate):
    lock.acquire()
    for level in range(1, 8):
        while True:
            if sum(map(len, list(card_play_data_bucket_levels[level].values()))) == card_data_buffer_size * len(card_play_data_bucket_levels[level]):
                break
            use_add = True
            if use_add:
                start_time = time.time()
                wait_buffer = []
                while True:
                    generate_card, pre_winrate = obtain_deck_info(request_agent_level=level)
                    if abs(pre_winrate - request_winrate) < 0.05:
                        break
                    else:
                        wait_buffer.append([generate_card, pre_winrate])
                    if time.time() - start_time > 5:
                        sorted_wait_buffer = sorted(wait_buffer, key=lambda x: abs(x[1] - request_winrate))
                        generate_card, pre_winrate = sorted_wait_buffer[0][0], sorted_wait_buffer[0][1]
                        break
            else:
                generate_card, pre_winrate = obtain_deck_info(request_agent_level=level)
            
            if len(card_play_data_bucket_levels[level][int(pre_winrate * 10)]) < card_data_buffer_size:
                card_play_data_bucket_levels[level][int(pre_winrate * 10)].append([generate_card, pre_winrate])
            else:
                continue
    lock.release()