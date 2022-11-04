import os
import json
import time
from copy import deepcopy

from envs import move_detector as md
from envs import move_selector as ms
from envs import game_utils
from envs.move_generator import MovesGener
from utils import flow_utils


class GameEnv(object):
    def __init__(self, players):
        """Create a Doudizhu game.

        Args:
            players: A dict of players. Key is the player's order/position and
                value is the player's instance. For example:
                    {
                        "first": Player(),
                        "second": Player(),
                        "third": Player(),
                        "landlord": Player(), (optional)
                        "landlord_up": Player(), (optional)
                        "landlord_down": Player(), (optional)
                    }
                If the `landlord`, `landlord_up` and `landlord_down` player are
                not given, the bid player will be used for each position
                according to the bid result.
        """
        self.players = players

        self.phase = "bid"  # bid or play
        self.game_over = False

        self.acting_player_position = None
        self.winner = None
        self.landlord_score = None

        self.three_landlord_cards = None
        self.bid_action_seq = []
        self.card_play_action_seq = []

        self.last_move_dict = {"landlord": [], "landlord_up": [], "landlord_down": []}
        self.played_cards = {"landlord": [], "landlord_up": [], "landlord_down": []}
        # Final bid score, -1 for player who not bid yet.
        self.bid_score_dict = {
            "first": -1,
            "second": -1,
            "third": -1,
            "landlord": -1,
            "landlord_up": -1,
            "landlord_down": -1
        }
        # Map player position to player order
        self.player_position_to_order = {
            "landlord": None,
            "landlord_up": None,
            "landlord_down": None,
        }
        self.info_sets = {
            "first": InfoSet("first"),
            "second": InfoSet("second"),
            "third": InfoSet("third"),
            "landlord": InfoSet("landlord"),
            "landlord_up": InfoSet("landlord_up"),
            "landlord_down": InfoSet("landlord_down"),
        }

        self.bomb_num = 0
        self.spring = {"landlord": 0, "farmer": 0}
        self.last_pid = "landlord"

    def card_play_init(self, card_play_data):
        """Initialize hand card for each player order.

        Args:
            card_play_data: a dict of hand card info. All cards are represented
                by card rank only.

                {
                    "first": [a list of 17 hand cards],
                    "second": [a list of 17 hand cards],
                    "third": [a list of 17 hand cards],
                    "three_landlord_cards": [al list of three landlord cards]
                }
        """
        assert len(card_play_data["first"]) == 17
        assert len(card_play_data["second"]) == 17
        assert len(card_play_data["third"]) == 17
        assert len(card_play_data["three_landlord_cards"]) == 3

        self.values = []
        self.info_sets["first"].player_hand_cards = card_play_data["first"]
        self.info_sets["second"].player_hand_cards = card_play_data["second"]
        self.info_sets["third"].player_hand_cards = card_play_data["third"]
        self.three_landlord_cards = card_play_data["three_landlord_cards"]
        self._get_acting_player_position()
        self.game_infoset = self._get_infoset()

        self.init_replay(card_play_data)

    def reset(self):
        """Reset game and accumulative values."""
        self.phase = "bid"
        self.game_over = False

        self.acting_player_position = None
        self.winner = None
        self.landlord_score = None

        self.three_landlord_cards = None
        self.bid_action_seq = []
        self.card_play_action_seq = []

        self.last_move_dict = {"landlord": [], "landlord_up": [], "landlord_down": []}
        self.played_cards = {"landlord": [], "landlord_up": [], "landlord_down": []}
        self.bid_score_dict = {
            "first": -1,
            "second": -1,
            "third": -1,
            "landlord": -1,
            "landlord_up": -1,
            "landlord_down": -1
        }
        self.player_position_to_order = {
            "landlord": None,
            "landlord_up": None,
            "landlord_down": None,
        }
        self.info_sets = {
            "first": InfoSet("first"),
            "second": InfoSet("second"),
            "third": InfoSet("third"),
            "landlord": InfoSet("landlord"),
            "landlord_up": InfoSet("landlord_up"),
            "landlord_down": InfoSet("landlord_down"),
        }

        self.bomb_num = 0
        self.spring = {"landlord": 0, "farmer": 0}
        self.last_pid = "landlord"

    def step(self):
        """Step a single bid or play move. Action is given by the according player in self.players."""
        action, value = self.players[self.acting_player_position].act(self.game_infoset)
        assert action in self.game_infoset.legal_actions, "Get invalid game action: {}".format(action)
        self.values.append(value)

        if self.phase == "bid":
            self.bid_action_seq.append(action[0])

            # Update bid score for player order.
            order = ["first", "second", "third"][len(self.bid_action_seq) - 1]
            self.bid_score_dict[order] = self.bid_action_seq[-1]

            # Max bid length or score is reached.
            if len(self.bid_action_seq) == 3 or max(self.bid_action_seq) == 3:
                max_bid = max(self.bid_action_seq)
                max_bid_idx = self.bid_action_seq.index(max_bid) % 3

                orders = ["first", "second", "third"]
                landlord_order = orders[max_bid_idx]
                landlord_down_order = orders[(max_bid_idx + 1) % 3]
                landlord_up_order = orders[(max_bid_idx + 2) % 3]

                # Update position to order map.
                self.player_position_to_order = {
                    "landlord": landlord_order,
                    "landlord_down": landlord_down_order,
                    "landlord_up": landlord_up_order,
                }

                # Update player hand card.
                self.info_sets["landlord"].player_hand_cards = sorted(self.info_sets[landlord_order].player_hand_cards + self.three_landlord_cards)
                self.info_sets["landlord_up"].player_hand_cards = self.info_sets[landlord_up_order].player_hand_cards
                self.info_sets["landlord_down"].player_hand_cards = self.info_sets[landlord_down_order].player_hand_cards

                # Update players using bidding player if no player is given for that position.
                if "landlord" not in self.players:
                    self.players["landlord"] = self.players[landlord_order]
                if "landlord_down" not in self.players:
                    self.players["landlord_down"] = self.players[landlord_down_order]
                if "landlord_up" not in self.players:
                    self.players["landlord_up"] = self.players[landlord_up_order]

                # Update final bid score for each position.
                self.bid_score_dict["landlord"] = self.bid_score_dict[landlord_order]
                self.bid_score_dict["landlord_down"] = self.bid_score_dict[landlord_down_order]
                self.bid_score_dict["landlord_up"] = self.bid_score_dict[landlord_up_order]

                # Bid phase is over, move to play phase if bid result is not a draw.
                if self.bid_action_seq != [0, 0, 0]:
                    self.phase = "play"
                self.acting_player_position = None
        else:
            # If action is not PASS, update spring info.
            if len(action) > 0:
                self.last_pid = self.acting_player_position

                if self.acting_player_position == "landlord":
                    self.spring["landlord"] += 1
                else:
                    self.spring["farmer"] += 1

            # If action is a BOMB or ROCKET.
            if game_utils.is_bomb(action):
                self.bomb_num += 1

            self.last_move_dict[self.acting_player_position] = action.copy()

            self.card_play_action_seq.append(action)
            self._update_acting_player_hand_cards(action)

            self.played_cards[self.acting_player_position] += action

            # Remove played landlord cards.
            if self.acting_player_position == "landlord" and len(action) > 0 and len(self.three_landlord_cards) > 0:
                for card in action:
                    if len(self.three_landlord_cards) > 0:
                        if card in self.three_landlord_cards:
                            self.three_landlord_cards.remove(card)
                    else:
                        break

        self._game_done()
        if not self.game_over:
            self._get_acting_player_position()
            self.game_infoset = self._get_infoset()

    def done(self):
        """Send done info to each player."""
        for player in self.players.values():
            if hasattr(player, "done"):
                player.done(self.game_infoset, self.winner)

    def init_replay(self, card_play_data):
        self.replay_info = {}
        card2count = {}
        for order in ["first", "second", "third"]:
            cards = card_play_data[order]
            for card in cards:
                color = card2count.get(card, 0)
                self.replay_info.setdefault("init", {}).setdefault(order, {}).setdefault(card, []).append(color)
                card2count[card] = color + 1

        landlord_card = {}
        for card in card_play_data["three_landlord_cards"]:
            color = card2count.get(card, 0)
            landlord_card.setdefault(card, []).append(color)
            card2count[card] = color + 1
        self.replay_info["init"]["three_landlord_cards"] = deepcopy(landlord_card)
        self.replay_info["threeLandlordCards"] = " ".join(
            [
                game_utils.convert_replay_card(card, landlord_card[card].pop())
                for card in card_play_data["three_landlord_cards"]
            ]
        )

    def save_replay(self, main_player_order=0, save_to_file=True, use_probs=False):
        """Save game record to a replay file.

        Args:
            main_player_order: player order of the bottom player in the replay.
                Default 0.
            save_to_file: save the replay to a JSON file. Default True.
            use_probs: whether use win rate to show the bid or move confidence.
                If false, the game value will be used. Default False.

        Returns:
            a dict of game replay.
        """
        for i, order in enumerate(("first", "second", "third")):
            self.replay_info.setdefault("bidPlayerInfo", []).append(
                {
                    "id": (i - main_player_order) % 3,
                    "index": i,
                    "role": order,
                    "agentInfo": {"name": self.players[order].name},
                }
            )

            init_cards = []
            for card, colors in self.replay_info["init"][order].items():
                init_cards.extend([game_utils.convert_replay_card(card, color) for color in colors])
            self.replay_info.setdefault("initHands", []).append(" ".join(init_cards))

        player_order_to_position = {v: k for k, v in self.player_position_to_order.items()}
        for i, order in enumerate(("first", "second", "third")):
            position = player_order_to_position[order]
            if position in self.players:
                agent_name = self.players[position].name
            else:
                agent_name = self.players[order].name
            self.replay_info.setdefault("playerInfo", []).append(
                {
                    "id": (i - main_player_order) % 3,
                    "index": i,
                    "role": "landlord" if position == "landlord" else "peasant",
                    "agentInfo": {"name": agent_name},
                }
            )

        bid_values = self.values[:len(self.bid_action_seq)]
        play_values = self.values[len(self.bid_action_seq):]

        for i, (bid, value) in enumerate(zip(self.bid_action_seq, bid_values)):
            order = ("first", "second", "third")[i]
            judge = "probs" if use_probs else "values"
            self.replay_info.setdefault("bidHistory", []).append(
                {
                    "playerIdx": i,
                    "bid": bid,
                    "info": {judge: {bid: value}}
                }
            )

        order_to_handcard = deepcopy(self.replay_info["init"])
        landlord_order = self.player_position_to_order["landlord"]
        landlord_handcard = order_to_handcard[landlord_order]
        for card, colors in self.replay_info["init"]["three_landlord_cards"].items():
            landlord_handcard[card] = colors + landlord_handcard.get(card, [])
        assert len(self.card_play_action_seq) == len(play_values)
        for i, (move, value) in enumerate(zip(self.card_play_action_seq, play_values)):
            position = ("landlord", "landlord_down", "landlord_up")[i % 3]
            order = self.player_position_to_order[position]
            index = ("first", "second", "third").index(order)
            move = " ".join([game_utils.convert_replay_card(m, order_to_handcard[order][m].pop(0)) for m in move])
            move = "pass" if move == "" else move
            judge = "probs" if use_probs else "values"
            self.replay_info.setdefault("moveHistory", []).append(
                {
                    "playerIdx": index,
                    "move": move,
                    "info": {judge: {move: value}},
                }
            )

        del self.replay_info["init"]

        if save_to_file:
            replay_dir = os.path.join(flow_utils.log_dir, "replays")
            os.makedirs(replay_dir) if not os.path.exists(replay_dir) else None
            replay_path = os.path.join(replay_dir, f"{int(time.time() * 1e9)}.json")
            with open(replay_path, "w+") as f:
                json.dump(self.replay_info, f)
            print(f"Save replay in {replay_path}")
        return deepcopy(self.replay_info)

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

    def _game_done(self):
        # If no player bids score at bid phase, game over.
        bid_game_done = (
            self.phase == "bid" and self.bid_action_seq == [0, 0, 0]
        )

        # If any player discards all his hand cards, game over.
        play_game_done = (
            self.phase == "play" and (
                len(self.info_sets["landlord"].player_hand_cards) == 0
                or len(self.info_sets["landlord_up"].player_hand_cards) == 0
                or len(self.info_sets["landlord_down"].player_hand_cards) == 0
            )
        )

        if bid_game_done or play_game_done:
            self.game_over = True

            # update game winner
            if bid_game_done:
                self.winner = "draw"
            else:
                if len(self.info_sets["landlord"].player_hand_cards) == 0:
                    self.winner = "landlord"
                else:
                    self.winner = "farmer"
            # update landlord score after the winner is determined
            self.landlord_score = self._get_landlord_score()

            # update flow summary
            self._update_flow_summary()

    def _update_flow_summary(self):
        if self.phase == "bid":
            summary = {
                f"GAME/draw": 1,
                f"GAME/spring": 0,
            }

        if self.phase == "play":
            players = []
            for pos in ["landlord", "landlord_up", "landlord_down"]:
                players.append(self.players[pos].name)
            player_info = "_".join(players)

            landlord_order = self.player_position_to_order["landlord"]
            farmer_order = [o for o in ["first", "second", "third"] if o != landlord_order]
            if self.winner == "landlord":
                winner_order = landlord_order
            else:
                winner_order = farmer_order

            summary = {
                f"WIN/{player_info}": int(self.winner == "landlord"),
                f"SCORE/{player_info}": self._get_landlord_score(),
                f"GAME/len_bid": len(self.bid_action_seq),
                f"GAME/len_play": len(self.card_play_action_seq),
                f"GAME/draw": 0,
                f"GAME/landlord_win": int(self.winner == "landlord"),
                f"GAME/farmer_win": int(self.winner != "landlord"),
                f"GAME/first_win": int("first" in winner_order),
                f"GAME/second_win": int("second" in winner_order),
                f"GAME/third_win": int("third" in winner_order),
                f"GAME/spring": int(self.spring["landlord"] == 1 or self.spring["farmer"] == 0),
                f"GAME/first_landlord": int(self.player_position_to_order["landlord"] == "first"),
                f"GAME/second_landlord": int(self.player_position_to_order["landlord"] == "second"),
                f"GAME/third_landlord": int(self.player_position_to_order["landlord"] == "third"),
            }

            if len(set(players)) > 1 and "Ours" in players:
                # assert "Ours" in players
                summary.update(
                    {
                        f"WIN/Ours": int((self.players["landlord"].name == "Ours") == (self.winner == "landlord")),
                        f"SCORE/Ours": self._get_landlord_score()
                        * (1 if self.players["landlord"].name == "Ours" else -1),
                    }
                )

        flow_utils.merge_scalar(summary)

    def _get_landlord_score(self):
        assert self.game_over is True, "Try to get score for not finished game."
        assert self.winner is not None, "Try to get score for game without winner."

        # Whether the winner is landlord.
        sign = 1 if self.winner == "landlord" else -1
        # Base score decided by bidding, it will be 0 if the game is a draw.
        score = max(self.bid_action_seq) if self.bid_action_seq else 0
        # Landlord wins or loses score for each farmer.
        score *= 2
        # Each bomb will double the score.
        score *= 2 ** self.bomb_num
        # If landlord achieves spring or framers achieve anti-spring, double the score.
        if self.spring["farmer"] == 0 or self.spring["landlord"] == 1:
            score *= 2

        return sign * score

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
        """Get the next player to make a decision."""
        def _get_next_pos(pos, all_pos):
            if pos is not None and pos not in all_pos:
                raise ValueError("Get invalid pos {} at {} phase.".format(
                    pos, self.phase))

            pos_idx = all_pos.index(pos) if pos is not None else -1
            next_pos_idx = (pos_idx + 1) % len(all_pos)
            return all_pos[next_pos_idx]

        pos = self.acting_player_position

        if self.phase == "bid":
            self.acting_player_position = _get_next_pos(pos, ["first", "second", "third"])
        else:
            self.acting_player_position = _get_next_pos(pos, ["landlord", "landlord_down", "landlord_up"])

        return self.acting_player_position

    def _update_acting_player_hand_cards(self, action):
        if action != []:
            for card in action:
                self.info_sets[self.acting_player_position].player_hand_cards.remove(card)
            self.info_sets[self.acting_player_position].player_hand_cards.sort()

    def _get_legal_bid_actions(self):
        """Return a list of list, representing all valid bid scores."""
        actions = [[0]]
        max_bid = max(self.bid_action_seq) if self.bid_action_seq else 0
        for bid in range(max_bid + 1, 4):
            actions.append([bid])
        return actions

    def _get_legal_card_play_actions(self):
        """Return a list of list, representing all valid moves."""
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
        # player_position
        # player_hand_cards
        # num_cards_left_dict
        if self.phase == "bid":
            self.info_sets[self.acting_player_position].num_cards_left_dict = {
                order: 17 for order in ["first", "second", "third"]
            }
        else:
            self.info_sets[self.acting_player_position].num_cards_left_dict = {
                pos: len(self.info_sets[pos].player_hand_cards) for pos in ["landlord", "landlord_up", "landlord_down"]
            }
        # three_landlord_cards
        if self.phase == "bid":
            self.info_sets[self.acting_player_position].three_landlord_cards = []
        else:
            self.info_sets[self.acting_player_position].three_landlord_cards = self.three_landlord_cards
        # card_play_action_seq
        self.info_sets[self.acting_player_position].card_play_action_seq = self.card_play_action_seq
        # other_hand_cards
        if self.phase == "bid":
            other_hand_cards = []
            for pos in ["first", "second", "third"]:
                if pos != self.acting_player_position:
                    other_hand_cards += self.info_sets[pos].player_hand_cards
            other_hand_cards += self.three_landlord_cards
            self.info_sets[self.acting_player_position].other_hand_cards = other_hand_cards
        else:
            other_hand_cards = []
            for pos in ["landlord", "landlord_up", "landlord_down"]:
                if pos != self.acting_player_position:
                    other_hand_cards += self.info_sets[pos].player_hand_cards
            self.info_sets[self.acting_player_position].other_hand_cards = other_hand_cards
        # legal_actions
        if self.phase == "bid":
            self.info_sets[self.acting_player_position].legal_actions = self._get_legal_bid_actions()
        else:
            self.info_sets[self.acting_player_position].legal_actions = self._get_legal_card_play_actions()
        # last_move
        self.info_sets[self.acting_player_position].last_move = self._get_last_move()
        # last_two_moves
        self.info_sets[self.acting_player_position].last_two_moves = self._get_last_two_moves()
        # last_move_dict
        if self.phase == "bid":
            bid_last_move_dict = {"first": [], "second": [], "third": []}
            self.info_sets[self.acting_player_position].last_move_dict = bid_last_move_dict
        else:
            self.info_sets[self.acting_player_position].last_move_dict = self.last_move_dict
        # played_cards
        if self.phase == "bid":
            bid_played_cards = {"first": [], "second": [], "third": []}
            self.info_sets[self.acting_player_position].played_cards = bid_played_cards
        else:
            self.info_sets[self.acting_player_position].played_cards = self.played_cards
        # all_handcards
        if self.phase == "bid":
            self.info_sets[self.acting_player_position].all_handcards = {
                pos: self.info_sets[pos].player_hand_cards for pos in ["first", "second", "third"]
            }
        else:
            self.info_sets[self.acting_player_position].all_handcards = {
                pos: self.info_sets[pos].player_hand_cards for pos in ["landlord", "landlord_down", "landlord_up"]
            }
        # last_pid
        self.info_sets[self.acting_player_position].last_pid = self.last_pid
        # bomb_num
        self.info_sets[self.acting_player_position].bomb_num = self.bomb_num
        # bid_action_seq
        self.info_sets[self.acting_player_position].bid_action_seq = self.bid_action_seq
        # is_bid_phase
        self.info_sets[self.acting_player_position].is_bid_phase = (self.phase == "bid")
        # bid_score_dict
        self.info_sets[self.acting_player_position].bid_score_dict = self.bid_score_dict
        # player_order
        player_position = self.info_sets[self.acting_player_position].player_position
        player_order = self.player_position_to_order.get(player_position)
        player_order = player_order or player_position
        self.info_sets[self.acting_player_position].player_order = player_order
        # player_positon_to_order
        self.info_sets[self.acting_player_position].player_position_to_order = self.player_position_to_order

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
        # Bid history. A list of bid score. Max length is 3.
        self.bid_action_seq = None
        # Game phase, whether is bid phase.
        self.is_bid_phase = None
        # Final bid score for each position, -1 for position not bid.
        self.bid_score_dict = None
        # Player order, use for identify different training agent.
        self.player_order = None
        # Map player position to order.
        self.player_position_to_order = None
