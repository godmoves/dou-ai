import json
import copy
import os
import logging
import requests
import collections
from datetime import datetime

from flask import Flask
from flask import jsonify
from flask import request
from flask import escape
from flask import Response
from flask import abort
from flask import make_response
from flask_cors import CORS
from prometheus_client import CollectorRegistry
from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client import Counter
from prometheus_client import generate_latest
from prometheus_client import multiprocess
from prometheus_client import Summary
import time
import pickle
import threading
import numpy as np

from configs import OnlineConfig
from envs.env import DummyAgent
from envs.game import GameEnv
from envs.game import InfoSet
from envs.game_utils import EnvCard2RealCard
from envs.game_utils import RealCard2EnvCard
from envs.game_utils import COLOR_ORDER
from envs.move_detector import get_move_type
from evaluations.local_agent import LocalAgent
from evaluations.local_mask_agent import LocalMaskAgent
from utils import logging_utils


MAX_REQUEST_DATA_SIZE = 65536
logging_utils.init_online_logging(force=True)
record_logger = logging.getLogger(logging_utils.COLLECTED_RECORDER)


app = Flask(__name__)
CORS(app)

# disable gpu
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# replay dir
replay_dir = "/cephfs/HZ-AI/project/doudizhu/replays"

# load agent using online config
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

pos_map = {0: "landlord", 1: "landlord_down", 2: "landlord_up"}
order_map = {0: "first", 1: "second", 2: "third"}

# dummy players used to save game replay
dummy_players = {
    "first": DummyAgent("first", name="Inspir.ai"),
    "second": DummyAgent("second", name="Inspir.ai"),
    "third": DummyAgent("third", name="Inspir.ai"),
}

# template used to save player performance
data_template = {
    "last_play": None,
    "loaction": None,
    "landlord": {"num": 0, "win": 0, "score": 0},
    "peasants": {"num": 0, "win": 0, "score": 0},
    "landlord_cheat": {"num": 0, "win": 0, "score": 0},
    "peasants_cheat": {"num": 0, "win": 0, "score": 0},
}

# player ip and location info
ip_info = {}

# online metrics
predict_request_time = Summary('dou_predict_api_request', 'Time spent processing request', ["service", "interface"]).labels(interface="/predict", service="dou-ai")
legal_request_time = Summary('dou_legal_api_request', 'Time spent processing request', ["service", "interface"]).labels(interface="/legal", service="dou-ai")
expection_counter = Counter('dou_expection_counter', 'Time spent processing request', ["service"]).labels(service="dou-ai")


deck = []
for i in range(3, 15):
    deck.extend([i for _ in range(4)])
deck.extend([17 for _ in range(4)])
deck.extend([20, 30])

lock = threading.Lock()


@app.route("/metrics")
def metrics():
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    data = generate_latest(registry)
    return Response(data, mimetype=CONTENT_TYPE_LATEST)


@app.route("/result", methods=["POST"])
def result():
    if request.method == "POST":
        # Handle reqeust too long
        if len(request.data) > MAX_REQUEST_DATA_SIZE:
            abort(make_response(jsonify({"status": -1, "message": "request too long"}), 403))

        # Create replay dir if not exist.
        if not os.path.exists(replay_dir):
            os.mkdir(replay_dir)
            os.mkdir(os.path.join(replay_dir, "summary"))
            os.mkdir(os.path.join(replay_dir, "files"))

        # Update human performance info
        _update_human_performance(request)

        # Save replay
        _save_game_replay(request)

    return jsonify({"status": 0, "message": "success"})


@app.route("/getcards", methods=["POST"])
def winrate2cardserver():
    
    def scale(win_rate, init, end):
        if end == 0:
            return (win_rate - init) / 2 + init
        elif init == 0:
            return end - (end - win_rate) / 2
    
    if request.method == "POST":
        try:
            if len(request.form) != 3:
                abort(make_response(jsonify({"status": -1, "message": f"request length {len(request.form)} !=3"}), 403))
            record_logger.info('{"getcards": "%s"}', escape(request.get_data(as_text=True)))
            
            request_winrate = float(request.form.get("winrate"))

            if request_winrate < 0.3 or request_winrate > 1:
                abort(make_response(jsonify({"status": -1, "message": f"request winrate {request_winrate} not in [0.3, 1]"}), 403))
            record_logger.info('{"getcards": "%s"}', escape(request.get_data(as_text=True)))

            if request_winrate > 0.95:
                request_winrate = scale(request_winrate, 0.95, 0)
            elif request_winrate < 0.4:
                request_winrate = scale(request_winrate, 0, 0.4)
            else:
                request_winrate = request_winrate
            
            request_level = int(request.form.get("level"))
            if request_level < 1 or request_level > 7:
                abort(make_response(jsonify({"status": -1, "message": f"request agent level {request_level} not in [1, 7]"}), 403))
            record_logger.info('{"getcards": "%s"}', escape(request.get_data(as_text=True)))

            # obtain card_play_data from buffer.
            candidate_card_play_data = card_play_data_bucket_levels[request_level][int(request_winrate * 10)]
            if len(candidate_card_play_data) == 0:  # buffer中数据为空时，在线生成数据。
                start_time = time.time()
                wait_buffer = []
                while True:
                    card_play_data, pre_winrate = obtain_deck_info(request_agent_level=request_level)
                    if abs(pre_winrate - request_winrate) < 0.05:
                        break
                    else:
                        wait_buffer.append([card_play_data, pre_winrate])
                    if time.time() - start_time > 2:
                        sorted_wait_buffer = sorted(wait_buffer, key=lambda x: abs(x[1] - request_winrate))
                        card_play_data, pre_winrate = sorted_wait_buffer[0][0], sorted_wait_buffer[0][1]
                        break
            else:
                sort_candidate_card_play_data = sorted(candidate_card_play_data, key=lambda x: abs(x[1] - request_winrate))
                card_play_data, pre_winrate = sort_candidate_card_play_data.pop(0)
                card_play_data_bucket_levels[request_level][int(request_winrate * 10)] = sort_candidate_card_play_data
                threading.Thread(target=fill_card_bucket, args=(request_winrate,)).start() # add new data for card play buffer.
            
            for key in card_play_data:
                card_play_data[key].sort(reverse=True)
            
            # add suits.
            card_play_dict = {k: "" for k in card_play_data}
            card_play_counter = {k: collections.Counter(card_play_data[k]) for k in card_play_data}
            for k, v in reversed(EnvCard2RealCard.items()):
                if k == 20:
                    suits = ["B"]
                elif k == 30:
                    suits = ["R"]
                else:
                    suits = ["S", "H", "C", "D"]
                np.random.shuffle(suits)
                for player in card_play_data:
                    for cnt in range(card_play_counter[player][k]):
                        card_play_dict[player] += suits.pop() + str(v) + ","
            for k in card_play_dict:  # pop last ","
                card_play_dict[k] = card_play_dict[k][:-1]
            first = card_play_dict["first"]
            second = card_play_dict["second"]
            third = card_play_dict["third"]
            threeLandlordCards = card_play_dict["three_landlord_cards"]
            # check info
            battle_id = request.form.get("battle_id")
            return jsonify({"status": 0, "message": "success", "first": first, "second": second, 
                "third": third, "threeLandlordCards": threeLandlordCards ,"battle_id": battle_id, "pre_winrate": pre_winrate})
        except Exception:
            expection_counter.inc()
            logging.exception("get exception when getcards")
            logging_utils.exception_dump("getcards", request.data)
            return jsonify({"status": -1, "message": "unkown error"})


@app.route("/predict", methods=["POST"])
@predict_request_time.time()
def predict():
    if request.method == "POST":
        try:
            # Handle request too long.
            if len(request.get_data()) > MAX_REQUEST_DATA_SIZE:
                abort(make_response(jsonify({"status": -1, "message": "request too long"}), 403))
            record_logger.info('{"predict": "%s"}', escape(request.get_data(as_text=True)))

            # Get current player IP
            _get_ip(request)

            # Return error info if the request is an invalid infoset.
            is_ok, info_set = _parse_infoset(request)
            if not is_ok:
                return info_set

            # Prediction
            deal_type = request.form.get("deal_type")
            level = request.form.get("level")
            if deal_type == "cut":
                print("Deal type: cut")
                action, value = players["adp_cut"].act(info_set)
            elif level:
                print("Level type: " + level)
                action, value = players["adp_lv" + level].act(info_set)
            else:
                action, value = players["adp"].act(info_set)
            result, win_rates, values = _parse_return(action, value, info_set)

            # Check info
            battle_id = request.form.get("battle_id")
            step_id = request.form.get("step_id")
            return jsonify({"status": 0, "message": "success", "result": result, "win_rates": win_rates, "values": values, "battle_id": battle_id, "step_id": step_id})
        except Exception:
            expection_counter.inc()
            logging.exception("get execption when predict")
            logging_utils.exception_dump("predict", request.data)
            return jsonify({"status": -1, "message": "unkown error"})


@app.route("/legal", methods=["POST"])
@legal_request_time.time()
def legal():
    if request.method == "POST":
        try:
            # Handle request too long.
            if len(request.get_data()) > MAX_REQUEST_DATA_SIZE:
                abort(make_response(jsonify({"status": -1, "message": "request too long"}), 403))
            record_logger.info('{"legal": "%s"}', escape(request.get_data(as_text=True)))

            player_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("player_hand_cards")]
            rival_move = [RealCard2EnvCard[c] for c in request.form.get("rival_move")]
            legal_actions = GameEnv.get_legal_card_play_actions_static(player_hand_cards, rival_move)
            legal_actions = _sort_legal_actions(legal_actions, player_hand_cards)
            legal_actions = ",".join(["".join([EnvCard2RealCard[a] for a in action]) for action in legal_actions])

            # Check info
            battle_id = request.form.get("battle_id")
            step_id = request.form.get("step_id")
            return jsonify({"status": 0, "message": "success", "legal_action": legal_actions, "battle_id": battle_id, "step_id": step_id})
        except Exception:
            expection_counter.inc()
            logging.exception("get execption when legal")
            logging_utils.exception_dump("legal", request.data)
            return jsonify({"status": -1, "message": "unkown error"})


def _sort_legal_actions(actions, hand_cards):
    def _is_bomb(action):
        if sorted(action) == [20, 30]:
            return 1
        return int(len(action) == 4 and len(set(action)) == 1)

    def _action_score(action):
        is_pass = 0
        is_bomb = 0
        main_split = 0
        kicker_split = 0
        main_rank = 0
        kicker_rank = 0

        if len(action) == 0:
            is_pass = 1
        else:
            is_bomb = _is_bomb(action)

            move_type = get_move_type(action)

            main_rank = move_type.get("rank", 20)
            main_len = move_type.get("len", 0)
            if main_len > 0:
                main_ranks = [main_rank + i for i in range(main_len)]
            else:
                main_ranks = [main_rank]

            kicker_ranks = []
            for c in action:
                if c not in main_ranks:
                    kicker_ranks.append(c)

            hand_counter = collections.Counter(hand_cards)
            action_counter = collections.Counter(action)

            for main_rank in main_ranks:
                if hand_counter[main_rank] != action_counter[main_rank]:
                    main_split = 1
                    break

            for kicker_rank in kicker_ranks:
                if hand_counter[kicker_rank] != action_counter[kicker_rank]:
                    kicker_split = 1
                    break

            main_rank = min(main_ranks)
            kicker_rank = sum(kicker_ranks)

        score = is_pass * 1e6 + is_bomb * 1e5 + main_split * 1e4
        score += kicker_split * 1e3 + main_rank * 1e2 + kicker_rank
        return score

    score_actions = [(_action_score(a), a) for a in actions]
    score_actions = sorted(score_actions)
    ordered_actions = [a[1] for a in score_actions]
    return ordered_actions


def _get_ip(request):
    # Figure out which player is playing by player IP.
    try:
        ip = request.headers.environ['HTTP_X_FORWARDED_FOR'].split(",")[0]
        if ip in ip_info:
            resp = ip_info[ip]
            print("Player ip: {}, city: {}".format(ip, resp))
        else:
            url = "https://www.ip138.com/iplookup.asp?ip={}&action=2".format(ip)
            try:
                resp = requests.get(url).text.split("归属地</td>")[1].split("</span>")[0].split("<span>")[1]
            except Exception as e:
                resp = None
            ip_info[ip] = resp
            print("Find new player ip: {}, city: {}".format(ip, resp))
        return ip
    except Exception as e:
        # print("Skip error:", e)
        return None


def _update_human_performance(request):
    # Player IP info
    ip = _get_ip(request)

    # Restore game log if exists.
    human_log = os.path.join(replay_dir, "summary/human_game_log.json")
    if os.path.exists(human_log):
        log = json.load(open(human_log, "r"))
    else:
        log = {"all": copy.deepcopy(data_template)}

    # Record human winrate info.
    cheating = request.form.get("cheating")
    human_position = int(request.form.get("human_player_position"))
    human_position = "landlord" if human_position == 0 else "peasants"
    human_win = int(request.form.get("winner") == human_position)
    game_score = abs(int(request.form.get("game_score")))
    if not human_win:
        game_score *= -1
    if human_position == "landlord":
        game_score *= 2
    if cheating == "yes":
        human_position += "_cheat"
    if ip and ip not in log:
        log[ip] = copy.deepcopy(data_template)
    log["all"][human_position]["num"] += 1
    log["all"][human_position]["win"] += human_win
    log["all"][human_position]["score"] += game_score
    if ip:
        # Update player performance
        log[ip][human_position]["num"] += 1
        log[ip][human_position]["win"] += human_win
        log[ip][human_position]["score"] += game_score

        # Update player location and last play time
        old_loc = log[ip].get("location")
        new_loc = ip_info.get(ip)
        if new_loc is not None:
            loc = new_loc
        elif old_loc is not None:
            ip_info[ip] = old_loc
            loc = old_loc
        else:
            loc = None
        log[ip]["location"] = loc
        log[ip]["last_play"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Print all player info
    print("\nHuman Performance:")
    for ip in log:
        location = log[ip].get("location")
        last_play = log[ip].get("last_play")
        print("player ip: {}, city: {}, last play: {}".format(ip, location, last_play))
        all_num, all_win, all_score = 0, 0, 0
        for role in ["landlord", "peasants"]:
            num, win, score = log[ip][role]["num"], log[ip][role]["win"], log[ip][role]["score"]
            print("  {} winrate: {:.2f}% ({} / {}) score: {:.2f}".format(role, win / max(1, num) * 100, win, num, score / max(1, num)))
            all_num += num
            all_win += win
            all_score += score
        print("  total winrate: {:.2f}% ({} / {}) score: {:.2f}".format(all_win / max(1, all_num) * 100, all_win, all_num, all_score / max(1, all_num)))
    print()
    json.dump(log, open(human_log, "w"), ensure_ascii=False, indent=2)


def _save_game_replay(request):
    # Save game replay
    init_player_id = int(request.form.get("init_player_id"))
    init_player_position = int(request.form.get("init_player_position"))
    landlord_hand_cards = request.form.get("landlord_hand_cards")
    landlord_down_hand_cards = request.form.get("landlord_down_hand_cards")
    landlord_up_hand_cards = request.form.get("landlord_up_hand_cards")
    three_landlord_cards = request.form.get("three_landlord_cards")
    card_play_action_seq = request.form.get("card_play_action_seq")
    card_play_action_seq = card_play_action_seq.split(",")
    bid_action_seq = request.form.get("bid_action_seq")
    bid_action_seq = list(map(int, bid_action_seq.split(",")))
    prediction_history = request.form.get("prediction_history")
    prediction_history = list(map(float, prediction_history.split(",")))
    prediction_move_history = request.form.get("prediction_move_history")
    prediction_move_history = prediction_move_history.split(",")
    replay_name = request.form.get("replay_name")

    # Prepare init game info
    pos_to_real_cards = {
        "landlord": landlord_hand_cards.split(","),
        "landlord_down": landlord_down_hand_cards.split(","),
        "landlord_up": landlord_up_hand_cards.split(","),
        "three_landlord_cards": three_landlord_cards.split(","),
    }
    for c in pos_to_real_cards["three_landlord_cards"]:
        pos_to_real_cards["landlord"].remove(c)
    pos_to_game_cards = {k: _parse_handcards(v) for k, v in pos_to_real_cards.items()}

    init_cards = {}
    for i in range(3):
        order = order_map[i]
        pos = pos_map[(init_player_position + i) % 3]
        init_cards[order] = pos_to_game_cards[pos]
    init_cards["three_landlord_cards"] = pos_to_game_cards["three_landlord_cards"]

    current_players = copy.deepcopy(dummy_players)
    human_order = (3 - init_player_id) % 3
    current_players[order_map[human_order]].name = "Human"
    game = GameEnv(current_players)
    game.card_play_init(init_cards)

    # Fix init cards color
    game.replay_info["init"] = {}
    for i in range(3):
        order_cards = {}
        order = order_map[i]
        pos = pos_map[(init_player_position + i) % 3]
        real_cards = pos_to_real_cards[pos]
        game_cards = pos_to_game_cards[pos]
        for r, rank in zip(real_cards, game_cards):
            if r[0] in COLOR_ORDER:
                color = COLOR_ORDER.index(r[0])
            else:
                color = "S"
            order_cards.setdefault(rank, []).append(color)
        game.replay_info["init"][order] = order_cards
    landlord_cards = {}
    real_landlord_cards = pos_to_real_cards["three_landlord_cards"]
    game_landlord_cards = pos_to_game_cards["three_landlord_cards"]
    for r, rank in zip(real_landlord_cards, game_landlord_cards):
        if r[0] in COLOR_ORDER:
            color = COLOR_ORDER.index(r[0])
        else:
            color = "S"
        landlord_cards.setdefault(rank, []).append(color)
    game.replay_info["init"]["three_landlord_cards"] = landlord_cards
    game.replay_info["threeLandlordCards"] = " ".join(real_landlord_cards)

    # Step bid and player actions
    for i, b in enumerate(bid_action_seq):
        order = order_map[i]
        b = [b]
        current_players[order].set_action(b, 0)
        game.step()

    for i, p in enumerate(card_play_action_seq):
        pos = pos_map[i % 3]
        p = [RealCard2EnvCard[c] for c in p]
        v = prediction_history[i + len(bid_action_seq)]
        current_players[pos].set_action(p, 0)
        game.step()

    replay_info = game.save_replay(
        main_player_order=human_order,
        save_to_file=False,
        use_probs=False,
    )

    # Fix agent prediction move
    for i in range(len(bid_action_seq)):
        agent_b = prediction_move_history[i]
        v = prediction_history[i]
        replay_info["bidHistory"][i]["info"]["values"] = {agent_b: v}

    for i in range(len(card_play_action_seq)):
        agent_p = prediction_move_history[i + len(bid_action_seq)]
        v = prediction_history[i + len(bid_action_seq)]
        replay_info["moveHistory"][i]["info"]["values"] = {agent_p: v}

    # Add ip and location info
    ip = _get_ip(request)
    replay_info["userInfo"] = {
        "ip": ip,
        "location": ip_info[ip]
    }

    # Add game result info
    human_position = int(request.form.get("human_player_position"))
    human_position = "landlord" if human_position == 0 else "peasants"
    winner_position = request.form.get("winner")
    game_score = abs(int(request.form.get("game_score")))
    winner_game_score = game_score * 2 if winner_position == "landlord" else game_score
    winner = "landlord" if winner_position == "landlord" else "peasant"
    replay_info["result"] = {
        "winner": winner,
        "score": winner_game_score,
    }
    replay_info["battleId"] = replay_name.split(".")[0]

    # Save replay to file
    replay_path = os.path.join(replay_dir, "files", replay_name)
    with open(replay_path, "w+") as f:
        json.dump(replay_info, f, ensure_ascii=False)
    print("Save replay to", replay_path)


def _parse_return(action, value, info_set):
    if app.debug:
        print("\nAction & Value")
        print(action, value)

    actions = [action]
    actions_confidence = [value]

    if info_set.is_bid_phase:
        actions = [a[0] for a in actions]
    else:
        actions = ["".join([EnvCard2RealCard[a] for a in action]) for action in actions]

    result = {}
    win_rates = {}
    values = {}
    for i in range(len(actions)):
        # Here, we calculate the win rate
        confidence = actions_confidence[i]
        win_rate = max(confidence, -1)
        win_rate = min(win_rate, 1)
        win_rates[actions[i]] = str(round((win_rate + 1) / 2, 4))
        result[actions[i]] = str(round(actions_confidence[i], 6))
        values[actions[i]] = "{:.4f}".format(confidence)
    return result, win_rates, values


def _parse_infoset(request):
    # is_bid_phase
    has_bid_info = request.form.get("is_bid_phase")
    if has_bid_info:
        is_bid_phase = int(request.form.get("is_bid_phase"))
    else:
        is_bid_phase = 0

    # player_position
    player_position = request.form.get("player_position")
    if player_position is None:
        return False, jsonify({"status": 8, "message": "player_position is not find"})
    if is_bid_phase:
        player_position = request.form.get("player_order")
    player_position = int(player_position)
    if player_position not in [0, 1, 2]:
        return False, jsonify({"status": 1, "message": "player_position must be 0, 1, or 2"})

    if is_bid_phase:
        infoset_player_position = order_map[player_position]
    else:
        infoset_player_position = pos_map[player_position]

    # player_hand_cards
    player_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("player_hand_cards")]
    if player_position == 0:
        if len(player_hand_cards) < 1 or len(player_hand_cards) > 20:
            return False, jsonify({"status": 2, "message": "the number of hand cards should be 1-20"})
    else:
        if len(player_hand_cards) < 1 or len(player_hand_cards) > 17:
            return False, jsonify({"status": 3, "message": "the number of hand cards should be 1-17"})

    # num_cards_left_dict
    num_cards_left = [
        int(request.form.get("num_cards_left_landlord")),
        int(request.form.get("num_cards_left_landlord_down")),
        int(request.form.get("num_cards_left_landlord_up")),
    ]
    if num_cards_left[player_position] != len(player_hand_cards):
        return False, jsonify({"status": 4, "message": "the number of cards left do not align with hand cards"})
    if (
        num_cards_left[0] < 0
        or num_cards_left[1] < 0
        or num_cards_left[2] < 0
        or num_cards_left[0] > 20
        or num_cards_left[1] > 17
        or num_cards_left[2] > 17
    ):
        return False, jsonify({"status": 5, "message": "the number of cards left not in range"})
    if is_bid_phase:
        num_cards_left_dict = {p: 17 for p in ["first", "second", "third"]}
    else:
        num_cards_left_dict = {pos_map[i]: num_cards_left[i] for i in range(3)}

    # three_landlord_cards
    if is_bid_phase:
        three_landlord_cards = []
    else:
        three_landlord_cards = [RealCard2EnvCard[c] for c in request.form.get("three_landlord_cards")]
    if len(three_landlord_cards) < 0 or len(three_landlord_cards) > 3:
        return False, jsonify({"status": 6, "message": "the number of landlord cards should be 0-3"})

    # card_play_action_seq
    if request.form.get("card_play_action_seq") == "":
        card_play_action_seq = []
    else:
        card_play_action_seq = [
            [RealCard2EnvCard[c] for c in cards]
            for cards in request.form.get("card_play_action_seq").split(",")
        ]

    # other_hand_cards
    other_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("other_hand_cards")]
    if is_bid_phase:
        other_hand_cards += [RealCard2EnvCard[c] for c in request.form.get("three_landlord_cards")]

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

    last_move_landlord = sorted([RealCard2EnvCard[c] for c in request.form.get("last_move_landlord")])
    last_move_landlord_down = sorted([RealCard2EnvCard[c] for c in request.form.get("last_move_landlord_down")])
    last_move_landlord_up = sorted([RealCard2EnvCard[c] for c in request.form.get("last_move_landlord_up")])
    if last_move_dict["landlord"] != last_move_landlord:
        return False, jsonify({"status": 9, "message": "landlord last move not match, {} != {}".format(
            last_move_dict["landlord"], last_move_landlord)})
    if last_move_dict["landlord_down"] != last_move_landlord_down:
        return False, jsonify({"status": 10, "message": "landlord down last move not match, {} != {}".format(
            last_move_dict["landlord_down"], last_move_landlord_down)})
    if last_move_dict["landlord_up"] != last_move_landlord_up:
        return False, jsonify({"status": 11, "message": "landlord up last move not match, {} != {}".format(
            last_move_dict["landlord_up"], last_move_landlord_up)})

    # played_cards
    played_cards = {}
    for pos in ["landlord", "landlord_up", "landlord_down"]:
        cards = [RealCard2EnvCard[c] for c in request.form.get(f"played_cards_{pos}")]
        played_cards[pos] = cards
    if is_bid_phase:
        for pos in ["first", "second", "third"]:
            played_cards[pos] = []

    # bomb_num
    bomb_num = int(request.form.get("bomb_num"))

    # bid_action_seq
    bid_action_seq = request.form.get("bid_action_seq")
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
    if len(bid_action_seq) > 3:
        return False, jsonify({"status": 7, "message": "the number of bid action is greater than 3"})

    # bid_score_dict
    # player_position_to_order
    bid_score_dict, player_position_to_order = _parse_bid(bid_action_seq)

    # player_order
    player_order = request.form.get("player_order")
    if player_order:
        player_order = order_map[int(player_order)]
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

    if app.debug:
        print("\nInfoset:")
        print(info_set.__dict__)

    return True, info_set


def _parse_handcards(handcards):
    """Convert web handcards to GameEnv cards."""
    game_handcards = []
    for c in handcards:
        if c == "RJ":
            c = "D"
        elif c == "BJ":
            c = "X"
        else:
            c = c[1]
        c = RealCard2EnvCard[c]
        game_handcards.append(c)
    return game_handcards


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

with open("/cephfs/HZ-AI/project/doudizhu/winrate2hands/card_play_data_bucket_levels.pkl", "rb") as f:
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

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agent backend")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=os.getenv("port", default=5001))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
