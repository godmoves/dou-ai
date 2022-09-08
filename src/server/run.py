import os

from envs.game import GameEnv
from envs.game import InfoSet
from evaluations.our_agent import OurAgent
from flask import Flask
from flask import jsonify
from flask import request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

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

# disable gpu
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# specify our_model_dir
os.environ["OUR_MODEL_DIR"] = "/cephfs/doudizhu/logs/exp.1662350281249893261/appo_checkpoint/learner_cid_0"

# use same model for all positon
player = OurAgent()
pos_map = {0: "landlord", 1: "landlord_down", 2: "landlord_up"}


@app.route("/bid", methods=["POST"])
def bid():
    # TODO(pwj): use NN for bid later.
    if request.method == "POST":
        try:
            player_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("player_hand_cards")]
            score = _get_simple_hand_score(player_hand_cards)
            print("Score: {}, hand: {}".format(score, player_hand_cards))
            if score > 46:
                result = win_rates = {0: "0.0", 1: "1.0"}
            else:
                result = win_rates = {0: "1.0", 1: "0.0"}
            return jsonify({"status": 0, "message": "success", "result": result, "win_rates": win_rates})
        except Exception:
            import traceback

            traceback.print_exc()
            return jsonify({"status": -1, "message": "unkown error"})


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        try:
            # Player postion
            player_position = request.form.get("player_position")
            if player_position not in ["0", "1", "2"]:
                return jsonify({"status": 1, "message": "player_position must be 0, 1, or 2"})
            player_position = int(player_position)

            # Player hand cards
            player_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("player_hand_cards")]
            if player_position == 0:
                if len(player_hand_cards) < 1 or len(player_hand_cards) > 20:
                    return jsonify({"status": 2, "message": "the number of hand cards should be 1-20"})
            else:
                if len(player_hand_cards) < 1 or len(player_hand_cards) > 17:
                    return jsonify({"status": 3, "message": "the number of hand cards should be 1-17"})

            # Number cards left
            num_cards_left = [
                int(request.form.get("num_cards_left_landlord")),
                int(request.form.get("num_cards_left_landlord_down")),
                int(request.form.get("num_cards_left_landlord_up")),
            ]
            if num_cards_left[player_position] != len(player_hand_cards):
                return jsonify({"status": 4, "message": "the number of cards left do not align with hand cards"})
            if (
                num_cards_left[0] < 0
                or num_cards_left[1] < 0
                or num_cards_left[2] < 0
                or num_cards_left[0] > 20
                or num_cards_left[1] > 17
                or num_cards_left[2] > 17
            ):
                return jsonify({"status": 5, "message": "the number of cards left not in range"})
            num_cards_left_dict = {pos_map[i]: num_cards_left[i] for i in range(3)}

            # Three landlord cards
            three_landlord_cards = [RealCard2EnvCard[c] for c in request.form.get("three_landlord_cards")]
            if len(three_landlord_cards) < 0 or len(three_landlord_cards) > 3:
                return jsonify({"status": 6, "message": "the number of landlord cards should be 0-3"})

            # Card play sequence
            if request.form.get("card_play_action_seq") == "":
                card_play_action_seq = []
            else:
                card_play_action_seq = [
                    [RealCard2EnvCard[c] for c in cards]
                    for cards in request.form.get("card_play_action_seq").split(",")
                ]

            # Other hand cards
            other_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("other_hand_cards")]
            if len(other_hand_cards) != sum(num_cards_left) - num_cards_left[player_position]:
                return jsonify(
                    {
                        "status": 7,
                        "message": "the number of the other hand cards do not align with the number of cards left",
                    }
                )

            # Last moves
            last_moves = []
            for field in ["last_move_landlord", "last_move_landlord_down", "last_move_landlord_up"]:
                last_moves.append([RealCard2EnvCard[c] for c in request.form.get(field)])

            # Played cards
            played_cards = {}
            for pos in ["landlord", "landlord_up", "landlord_down"]:
                cards = [RealCard2EnvCard[c] for c in request.form.get(f"played_cards_{pos}")]
                played_cards[pos] = cards

            # Bomb Num
            bomb_num = int(request.form.get("bomb_num"))

            # Last two moves
            last_two_moves = card_play_action_seq[-2:]
            while len(last_two_moves) < 2:
                last_two_moves.insert(0, [])

            # Last move dict
            last_move_dict = {
                "landlord": [],
                "landlord_down": [],
                "landlord_up": [],
            }
            last_move_dict[pos_map[(player_position + 2) % 3]] = last_two_moves[-1]
            last_move_dict[pos_map[(player_position + 1) % 3]] = last_two_moves[-2]
            if len(card_play_action_seq) >= 3:
                last_move_dict[pos_map[player_position]] = card_play_action_seq[-3]

            # All handcards
            all_handcards = {}
            for pos in ["landlord", "landlord_up", "landlord_down"]:
                cards = [RealCard2EnvCard[c] for c in request.form.get(f"handcards_{pos}")]
                all_handcards[pos] = cards

            # InfoSet
            info_set = InfoSet(player_position=pos_map[player_position])
            info_set.player_hand_cards = player_hand_cards
            info_set.num_cards_left_dict = num_cards_left_dict
            info_set.three_landlord_cards = three_landlord_cards
            info_set.card_play_action_seq = card_play_action_seq
            info_set.other_hand_cards = other_hand_cards
            info_set.last_moves = last_moves
            info_set.played_cards = played_cards
            info_set.bomb_num = bomb_num
            info_set.last_two_moves = last_two_moves
            info_set.last_move_dict = last_move_dict
            info_set.all_handcards = all_handcards

            # Get rival move and legal_actions
            rival_move = []
            if len(card_play_action_seq) != 0:
                if len(card_play_action_seq[-1]) == 0:
                    rival_move = card_play_action_seq[-2]
                else:
                    rival_move = card_play_action_seq[-1]
            info_set.rival_move = rival_move
            info_set.legal_actions = GameEnv.get_legal_card_play_actions_static(player_hand_cards, rival_move)

            # Prediction
            action, value = player.act(info_set)
            # TODO(pwj): add action value info.
            actions = [action]
            actions_confidence = [value]
            actions = ["".join([EnvCard2RealCard[a] for a in action]) for action in actions]
            result = {}
            win_rates = {}
            for i in range(len(actions)):
                # Here, we calculate the win rate
                confidence = actions_confidence[i]
                if info_set.player_position != "landlord":
                    confidence *= 2
                win_rate = max(confidence, -1)
                win_rate = min(win_rate, 1)
                win_rates[actions[i]] = str(round((win_rate + 1) / 2, 4))
                result[actions[i]] = str(round(actions_confidence[i], 6))

            ############## DEBUG ################
            if app.debug:
                print("--------------- DEBUG START --------------")
                command = 'curl --data "'
                parameters = []
                for key in request.form:
                    parameters.append(key + "=" + request.form.get(key))
                    print(key + ":", request.form.get(key))
                command += "&".join(parameters)
                command += '" "http://127.0.0.1:5000/predict"'
                print("Command:", command)
                print("Rival Move:", rival_move)
                print("legal_actions:", info_set.legal_actions)
                print("Result:", result)
                print("--------------- DEBUG END --------------")
            ############## DEBUG ################
            return jsonify({"status": 0, "message": "success", "result": result, "win_rates": win_rates})
        except Exception:
            import traceback

            traceback.print_exc()
            return jsonify({"status": -1, "message": "unkown error"})


@app.route("/legal", methods=["POST"])
def legal():
    if request.method == "POST":
        try:
            player_hand_cards = [RealCard2EnvCard[c] for c in request.form.get("player_hand_cards")]
            rival_move = [RealCard2EnvCard[c] for c in request.form.get("rival_move")]
            legal_actions = GameEnv.get_legal_card_play_actions_static(player_hand_cards, rival_move)
            legal_actions = ",".join(["".join([EnvCard2RealCard[a] for a in action]) for action in legal_actions])
            return jsonify({"status": 0, "message": "success", "legal_action": legal_actions})
        except Exception:
            import traceback

            traceback.print_exc()
            return jsonify({"status": -1, "message": "unkown error"})


def _get_simple_hand_score(init_player_hand_cards):
    score = {30: 10, 20: 9, 17: 8, 14: 7, 13: 6, 12: 5, 11: 4, 10: 3}
    return sum([score.get(c, 0) for c in init_player_hand_cards])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agent backend")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
