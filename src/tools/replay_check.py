import json
import sys
import requests

from configs import OnlineConfig
from evaluations.local_agent import LocalAgent
from envs.game import GameEnv
from envs.game_utils import RealCard2EnvCard
from envs.env import DummyAgent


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
    return sorted(game_handcards)


game_id = sys.argv[1]
print("Battle ID:", game_id)
replay = requests.get(f"http://dou.inspirgames.com:30150/db/tournament/getfile?name=doudizhu&filename={game_id}.json")
replay = json.loads(replay.text)
config = OnlineConfig().config["config"]
# TODO(pwj): get level from replay file
level = 7
agent = LocalAgent(ckpt_path=config[f"adp_lv{level}_model_path"])

first_cards = _parse_handcards(replay["initHands"][0].split(" "))
second_cards = _parse_handcards(replay["initHands"][1].split(" "))
third_cards = _parse_handcards(replay["initHands"][2].split(" "))
three_landlord_cards = _parse_handcards(replay["threeLandlordCards"].split(" "))

init_cards = {
    "first": first_cards,
    "second": second_cards,
    "third": third_cards,
    "three_landlord_cards": three_landlord_cards,
}

human_index = [p["index"] for p in replay["bidPlayerInfo"] if p["agentInfo"]["name"] == "Human"]
assert len(human_index) == 1, "Human index length: {}".format(len(human_index))
human_index = human_index[0]


players = {
    "first": DummyAgent("first"),
    "second": DummyAgent("second"),
    "third": DummyAgent("third"),
}

i = 0
game = GameEnv(players)
game.card_play_init(init_cards)

while not game.game_over:
    if game.game_infoset.is_bid_phase:
        move = replay["bidHistory"][i]
        index = move["playerIdx"]
        value = list(move["info"].get("values", {0: 0}).values())[0]
        move = [int(move["bid"])]
    else:
        move = replay["moveHistory"][i - len(replay["bidHistory"])]
        index = move["playerIdx"]
        value = list(move["info"].get("values", {0: 0}).values())[0]
        if move["move"] == "pass":
            move = []
        else:
            move = _parse_handcards(move["move"].split(" "))

    if index != human_index:
        ai_move, ai_value = agent.act(game.game_infoset)
        if move != ai_move:
            print(game.game_infoset.__dict__)
            print(i, move, value)
            print("AI", ai_move, ai_value)

    players[game.game_infoset.player_position].set_action(move, 0)
    game.step()

    i += 1

print(game.game_over)
print(game.winner)
print(game.landlord_score)



