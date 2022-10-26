import random
import os
import json
import time
from copy import deepcopy

from configs import config
from envs import move_detector as md
from envs import move_selector as ms
from envs import game_utils
from envs.move_generator import MovesGener
from utils import flow_utils
from utils.flow_utils import flow


class GameEnv(object):
    def __init__(self, players):
        self.players = players

        self.game_over = False

        self.acting_player_position = None
        self.winner = None

        self.three_landlord_cards = None
        self.player_utility_dict = None

        self.card_play_action_seq = []

        self.last_move_dict = {"landlord": [], "landlord_up": [], "landlord_down": []}

        self.played_cards = {"landlord": [], "landlord_up": [], "landlord_down": []}

        self.last_move = []
        self.last_two_moves = []

        self.info_sets = {
            "landlord": InfoSet("landlord"),
            "landlord_up": InfoSet("landlord_up"),
            "landlord_down": InfoSet("landlord_down"),
        }

        self.bomb_num = 0
        self.spring = {"landlord": 0, "farmer": 0}
        self.last_pid = "landlord"

        # Accumulative value used for player evaluation.
        self.num_wins = {"landlord": 0, "farmer": 0}
        self.num_scores = {"landlord": 0, "farmer": 0}

    def card_play_init(self, card_play_data):
        self.values = []
        self.info_sets["landlord"].player_hand_cards = card_play_data["landlord"]
        self.info_sets["landlord_up"].player_hand_cards = card_play_data["landlord_up"]
        self.info_sets["landlord_down"].player_hand_cards = card_play_data["landlord_down"]
        self.three_landlord_cards = card_play_data["three_landlord_cards"]
        self._get_acting_player_position()
        self.game_infoset = self._get_infoset()

        self.init_replay()

    def reset(self):
        self.card_play_action_seq = []

        self.three_landlord_cards = None
        self.game_over = False

        self.acting_player_position = None
        self.player_utility_dict = None

        self.last_move_dict = {"landlord": [], "landlord_up": [], "landlord_down": []}

        self.played_cards = {"landlord": [], "landlord_up": [], "landlord_down": []}

        self.last_move = []
        self.last_two_moves = []

        self.info_sets = {
            "landlord": InfoSet("landlord"),
            "landlord_up": InfoSet("landlord_up"),
            "landlord_down": InfoSet("landlord_down"),
        }

        self.bomb_num = 0
        self.last_pid = "landlord"

    def step(self):
        action, value = self.players[self.acting_player_position].act(self.game_infoset)
        assert action in self.game_infoset.legal_actions
        self.values.append(value)

        if len(action) > 0:
            self.last_pid = self.acting_player_position

        if game_utils.is_bomb(action):
            self.bomb_num += 1

        self.last_move_dict[self.acting_player_position] = action.copy()

        self.card_play_action_seq.append(action)
        self._update_acting_player_hand_cards(action)

        self.played_cards[self.acting_player_position] += action

        if self.acting_player_position == "landlord" and len(action) > 0 and len(self.three_landlord_cards) > 0:
            for card in action:
                if len(self.three_landlord_cards) > 0:
                    if card in self.three_landlord_cards:
                        self.three_landlord_cards.remove(card)
                else:
                    break

        self.game_done()
        if not self.game_over:
            self._get_acting_player_position()
            self.game_infoset = self._get_infoset()

    def done(self):
        for player in self.players.values():
            if hasattr(player, "done"):
                player.done(self.game_infoset, self.winner)

    def init_replay(self):
        self.replay_info = {}
        card2count = {}
        for position, cards in self.game_infoset.all_handcards.items():
            for card in cards:
                color = card2count.get(card, 0)
                self.replay_info.setdefault("init", {}).setdefault(position, {}).setdefault(card, []).append(color)
                card2count[card] = color + 1

        from copy import deepcopy

        landlord_card = deepcopy(self.replay_info["init"]["landlord"])
        self.replay_info["threeLandlordCards"] = " ".join(
            [
                game_utils.convert_replay_card(card, landlord_card[card].pop())
                for card in self.game_infoset.three_landlord_cards
            ]
        )

    def save_replay(self):
        for i, position in enumerate(("landlord", "landlord_down", "landlord_up")):
            self.replay_info.setdefault("playerInfo", []).append(
                {
                    "id": i,
                    "index": i,
                    "role": "landlord" if position == "landlord" else "peasant",
                    "agentInfo": {"name": self.players[position].name},
                }
            )

            init_cards = []
            for card, colors in self.replay_info["init"][position].items():
                init_cards.extend([game_utils.convert_replay_card(card, color) for color in colors])
            self.replay_info.setdefault("initHands", []).append(" ".join(init_cards))

        from copy import deepcopy

        position2init = deepcopy(self.replay_info["init"])
        assert len(self.card_play_action_seq) == len(self.values)
        for i, (move, value) in enumerate(zip(self.card_play_action_seq, self.values)):
            position = ("landlord", "landlord_down", "landlord_up")[i % 3]
            move = " ".join([game_utils.convert_replay_card(m, position2init[position][m].pop()) for m in move])
            move = "pass" if move == "" else move
            self.replay_info.setdefault("moveHistory", []).append(
                {
                    "playerIdx": i % 3,
                    "move": move,
                    "info": {"values": {move: value}},
                }
            )
        del self.replay_info["init"]

        replay_dir = os.path.join(flow_utils.log_dir, "replays")
        os.makedirs(replay_dir) if not os.path.exists(replay_dir) else None
        replay_file = os.path.join(replay_dir, f"{int(time.time() * 1e9)}.json")
        with open(replay_file, "w+") as f:
            json.dump(self.replay_info, f)
        print(f"save replay in {replay_file}")

    @staticmethod
    def get_legal_card_play_actions_static(player_hand_cards, rival_move):
        mg = MovesGener(player_hand_cards)

        rival_type = md.get_move_type(rival_move)
        rival_move_type = rival_type["type"]
        rival_move_len = rival_type.get("len", 1)
        moves = list()

        if rival_move_type == md.TYPE_0_PASS:
            moves = mg.gen_moves()

        elif rival_move_type == md.TYPE_1_SINGLE:
            all_moves = mg.gen_type_1_single()
            moves = ms.filter_type_1_single(all_moves, rival_move)

        elif rival_move_type == md.TYPE_2_PAIR:
            all_moves = mg.gen_type_2_pair()
            moves = ms.filter_type_2_pair(all_moves, rival_move)

        elif rival_move_type == md.TYPE_3_TRIPLE:
            all_moves = mg.gen_type_3_triple()
            moves = ms.filter_type_3_triple(all_moves, rival_move)

        elif rival_move_type == md.TYPE_4_BOMB:
            all_moves = mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()
            moves = ms.filter_type_4_bomb(all_moves, rival_move)

        elif rival_move_type == md.TYPE_5_KING_BOMB:
            moves = []

        elif rival_move_type == md.TYPE_6_3_1:
            all_moves = mg.gen_type_6_3_1()
            moves = ms.filter_type_6_3_1(all_moves, rival_move)

        elif rival_move_type == md.TYPE_7_3_2:
            all_moves = mg.gen_type_7_3_2()
            moves = ms.filter_type_7_3_2(all_moves, rival_move)

        elif rival_move_type == md.TYPE_8_SERIAL_SINGLE:
            all_moves = mg.gen_type_8_serial_single(repeat_num=rival_move_len)
            moves = ms.filter_type_8_serial_single(all_moves, rival_move)

        elif rival_move_type == md.TYPE_9_SERIAL_PAIR:
            all_moves = mg.gen_type_9_serial_pair(repeat_num=rival_move_len)
            moves = ms.filter_type_9_serial_pair(all_moves, rival_move)

        elif rival_move_type == md.TYPE_10_SERIAL_TRIPLE:
            all_moves = mg.gen_type_10_serial_triple(repeat_num=rival_move_len)
            moves = ms.filter_type_10_serial_triple(all_moves, rival_move)

        elif rival_move_type == md.TYPE_11_SERIAL_3_1:
            all_moves = mg.gen_type_11_serial_3_1(repeat_num=rival_move_len)
            moves = ms.filter_type_11_serial_3_1(all_moves, rival_move)

        elif rival_move_type == md.TYPE_12_SERIAL_3_2:
            all_moves = mg.gen_type_12_serial_3_2(repeat_num=rival_move_len)
            moves = ms.filter_type_12_serial_3_2(all_moves, rival_move)

        elif rival_move_type == md.TYPE_13_4_2:
            all_moves = mg.gen_type_13_4_2()
            moves = ms.filter_type_13_4_2(all_moves, rival_move)

        elif rival_move_type == md.TYPE_14_4_22:
            all_moves = mg.gen_type_14_4_22()
            moves = ms.filter_type_14_4_22(all_moves, rival_move)

        if rival_move_type not in [md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB]:
            moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

        if len(rival_move) != 0:  # rival_move is not 'pass'
            moves = moves + [[]]

        for m in moves:
            m.sort()

        # remove repeat moves.
        moves = game_utils.rm_repeat(moves)

        return moves

    def game_done(self):
        if (
            len(self.info_sets["landlord"].player_hand_cards) == 0
            or len(self.info_sets["landlord_up"].player_hand_cards) == 0
            or len(self.info_sets["landlord_down"].player_hand_cards) == 0
        ):
            # if one of the three players discards his hand,
            # then game is over.
            self._compute_player_utility()
            self._update_num_wins_scores()

            self.game_over = True

            # save replay
            if random.random() < config.exp_config.save_replay_rate:
                self.save_replay()

            # summary
            self._update_flow_summary()

    def _update_flow_summary(self):
        players = [p.name for _, p in sorted(self.players.items())]
        player_info = "_".join(players)

        summary = {
            f"WIN/{player_info}": self.winner == "landlord",
            f"SCORE/{player_info}": self.num_scores["landlord"],
        }

        if len(set(players)) > 1:
            assert "Ours" in players
            summary.update(
                {
                    f"WIN/Ours": (self.players["landlord"].name == "Ours") == (self.winner == "landlord"),
                    f"SCORE/Ours": self.num_scores["landlord"]
                    * (1 if self.players["landlord"].name == "Ours" else -1),
                }
            )

        flow_utils.merge_scalar(summary)

    def _compute_player_utility(self):
        if len(self.info_sets["landlord"].player_hand_cards) == 0:
            self.player_utility_dict = {"landlord": 2, "farmer": -1}
        else:
            self.player_utility_dict = {"landlord": -2, "farmer": 1}

    def _update_num_wins_scores(self):
        for pos, utility in self.player_utility_dict.items():
            base_score = 2 if pos == "landlord" else 1
            if utility > 0:
                self.num_wins[pos] += 1
                self.winner = pos
                self.num_scores[pos] += base_score * (2**self.bomb_num)
            else:
                self.num_scores[pos] -= base_score * (2**self.bomb_num)

    def _get_last_move(self):
        last_move = []
        if len(self.card_play_action_seq) != 0:
            if len(self.card_play_action_seq[-1]) == 0:
                last_move = self.card_play_action_seq[-2]
            else:
                last_move = self.card_play_action_seq[-1]

        return last_move

    def _get_last_two_moves(self):
        last_two_moves = [[], []]
        for card in self.card_play_action_seq[-2:]:
            last_two_moves.insert(0, card)
            last_two_moves = last_two_moves[:2]
        return last_two_moves

    def _get_acting_player_position(self):
        if self.acting_player_position is None:
            self.acting_player_position = "landlord"

        else:
            if self.acting_player_position == "landlord":
                self.acting_player_position = "landlord_down"

            elif self.acting_player_position == "landlord_down":
                self.acting_player_position = "landlord_up"

            else:
                self.acting_player_position = "landlord"

        return self.acting_player_position

    def _update_acting_player_hand_cards(self, action):
        if action != []:
            for card in action:
                self.info_sets[self.acting_player_position].player_hand_cards.remove(card)
            self.info_sets[self.acting_player_position].player_hand_cards.sort()

    def _get_legal_card_play_actions(self):
        player_hand_cards = self.info_sets[self.acting_player_position].player_hand_cards

        action_sequence = self.card_play_action_seq

        rival_move = []
        if len(action_sequence) != 0:
            if len(action_sequence[-1]) == 0:
                rival_move = action_sequence[-2]
            else:
                rival_move = action_sequence[-1]

        moves = self.get_legal_card_play_actions_static(player_hand_cards, rival_move)
        return moves

    def _get_infoset(self):
        self.info_sets[self.acting_player_position].last_pid = self.last_pid

        self.info_sets[self.acting_player_position].legal_actions = self._get_legal_card_play_actions()

        self.info_sets[self.acting_player_position].bomb_num = self.bomb_num

        self.info_sets[self.acting_player_position].last_move = self._get_last_move()

        self.info_sets[self.acting_player_position].last_two_moves = self._get_last_two_moves()

        self.info_sets[self.acting_player_position].last_move_dict = self.last_move_dict

        self.info_sets[self.acting_player_position].num_cards_left_dict = {
            pos: len(self.info_sets[pos].player_hand_cards) for pos in ["landlord", "landlord_up", "landlord_down"]
        }

        self.info_sets[self.acting_player_position].other_hand_cards = []
        for pos in ["landlord", "landlord_up", "landlord_down"]:
            if pos != self.acting_player_position:
                self.info_sets[self.acting_player_position].other_hand_cards += self.info_sets[pos].player_hand_cards

        self.info_sets[self.acting_player_position].played_cards = self.played_cards
        self.info_sets[self.acting_player_position].three_landlord_cards = self.three_landlord_cards
        self.info_sets[self.acting_player_position].card_play_action_seq = self.card_play_action_seq

        self.info_sets[self.acting_player_position].all_handcards = {
            pos: self.info_sets[pos].player_hand_cards for pos in ["landlord", "landlord_up", "landlord_down"]
        }

        return deepcopy(self.info_sets[self.acting_player_position])


class InfoSet(object):
    """
    The game state is described as infoset, which
    includes all the information in the current situation,
    such as the hand cards of the three players, the
    historical moves, etc.
    """

    def __init__(self, player_position):
        # The player position, i.e., landlord, landlord_down, or landlord_up
        self.player_position = player_position
        # The hand cards of the current player. A list.
        self.player_hand_cards = None
        # The number of cards left for each player. It is a dict with str-->int
        self.num_cards_left_dict = None
        # The three landlord cards. A list.
        self.three_landlord_cards = None
        # The historical moves. It is a list of list
        self.card_play_action_seq = None
        # The union of the hand cards of the other two players for the current player
        self.other_hand_cards = None
        # The legal actions for the current move. It is a list of list
        self.legal_actions = None
        # The most recent valid move
        self.last_move = None
        # The most recent two moves
        self.last_two_moves = None
        # The last moves for all the positions
        self.last_move_dict = None
        # The played cards so far. It is a list.
        self.played_cards = None
        # The hand cards of all the players. It is a dict.
        # (This is cheating info and it should not be used for agent policy.)
        self.all_handcards = None
        # Last player position that plays a valid move, i.e., not `pass`
        self.last_pid = None
        # The number of bombs played so far
        self.bomb_num = None
