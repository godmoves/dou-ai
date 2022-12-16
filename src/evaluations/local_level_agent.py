import os
import copy
import time
import random
from collections import Counter

import numpy as np
import torch

from ai.actions import output2action
from ai.features import obs2input
from ai.network import Network
from configs import OnlineConfig
from envs.env import Observation
from envs.env import SimObservation
from envs.game_utils import *
from envs.move_detector import get_move_type
from evaluations.local_agent import LocalAgent


class LocalLevelAgent(object):
    """Local agent with some randomness to make it match the strength of the target level."""

    def __init__(self, argmax=True, level=7):
        config = OnlineConfig().config["config"]
        ckpt_path = config["adp_lv7_model_path"] if level >= 4 else config["adp_lv4_model_path"]

        self.name = "LocalLevelAgent"
        self.argmax = argmax
        self.level = level
        # probability to choose the first action
        self.ratio = {1: 0.4, 2: 0.6, 3: 0.8, 4: 0.65, 5: 0.7, 6: 0.9, 7: 1.0}[level]
        # reference agent to mask irrational moves
        self.ref_agent = LocalAgent(ckpt_path)

        # load checkpoints
        assert ckpt_path is not None
        if os.path.isfile(ckpt_path):
            ckpt_dir, ckpt_file = os.path.split(ckpt_path)
        else:
            ckpt_dir = ckpt_path
            ckpts = sorted(list(os.listdir(ckpt_dir)))
            ckpt_file = ckpts[-1] if len(ckpts) else None
        checkpoint = os.path.join(ckpt_dir, ckpt_file)
        mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(checkpoint)))
        print(f"loading checkpoint: {checkpoint} (last modified time: {mtime})")

        network = Network()
        network.requires_grad_(False)
        npz_file = np.load(checkpoint)
        weights = [npz_file[file] for file in npz_file]
        for target_p, p in zip(network.parameters(), weights):
            target_p.copy_(torch.from_numpy(p))
        self.network = network.eval()

    def act(self, infoset):
        if infoset.is_bid_phase:
            a, v = self._act(infoset, infoset.legal_actions)
            if self.level <= 4 and random.random() > self.ratio:
                # sample a random bid action for low level agent
                a = random.choice(infoset.legal_actions)
            return a, v
        else:
            legal_actions = copy.deepcopy(infoset.legal_actions)
            # mask potential bad moves for agent if there are enough cards
            if self.level <= 3 and len(infoset.player_hand_cards) > 5:
                legal_actions = self._mask_irrational_actions(infoset, legal_actions)
            elif self.level in [5, 6]:
                legal_actions = self._mask_irrational_actions_high(infoset, legal_actions)

            n = min(2, len(legal_actions))
            # if there are too few cards left, choose the first action to avoid mistakes
            if min(infoset.num_cards_left_dict.values()) <= 3 or len(infoset.player_hand_cards) <= 5:
                n = 1

            actions = []
            for i in range(n):
                a, v = self._act(infoset, legal_actions)
                print("candidate action", i, a)
                legal_actions.remove(a)
                actions.append((a, v))

            legal_actions = None
            idx = 0
            if len(actions) > 1:
                idx = np.random.choice([0, 1], p=[self.ratio, 1.0 - self.ratio])
            a, v = actions[idx]
            print("final action", a, v)
            return a, v

    def _act(self, infoset, legal_actions):
        selected = []
        while True:
            action, value = self._forward(infoset, selected, legal_actions)
            if infoset.is_bid_phase:
                selected.append(action)
                break
            else:
                num, card = action
                if num == 0:
                    break
                selected += [card for _ in range(num)]
                selected = sorted(selected)
        return selected, value

    def _mask_irrational_actions_high(self, infoset, legal_actions):
        """Exclude irrational actions from legal action set for high level agent."""
        def _get_rival_move(seq):
            seq = [[], []] + seq
            last_one = seq[-1]
            last_two = seq[-2]
            return last_one if last_one else last_two

        ref_move, _ = self.ref_agent.act(copy.deepcopy(infoset))
        ref_move_type = get_move_type(ref_move)["type"]

        # These move types can't be played by this agent unless as a response.
        passive_type = [TYPE_13_4_2, TYPE_14_4_22]

        rival_move = _get_rival_move(infoset.card_play_action_seq)
        rival_type = get_move_type(rival_move)["type"]

        filtered_actions = []
        for a in legal_actions:
            a_type = get_move_type(a)["type"]
            # 1. remove passive move type if rival not play them.
            if rival_type not in passive_type and a_type in passive_type:
                continue
        # 6. pass if ref agent pass.
        if len(ref_move) == 0:
            filtered_actions = [[]]
        # If there is no action left, recover legal actions.
        if len(filtered_actions) == 0:
            filtered_actions = legal_actions
        return filtered_actions

    def _mask_irrational_actions(self, infoset, legal_actions):
        """Exclude irrational actions from legal action set."""
        def _is_bomb(a):
            if sorted(a) == [20, 30]:
                return True
            return len(a) == 4 and len(set(a)) == 1

        def _has_large_card(a):
            # More than one card with the max rank larger than or equal to A.
            # Or a single red joker.
            return (len(a) > 1 and max(a) >= 14) or (len(a) == 1 and max(a) >= 30)

        def _get_rival_move(seq):
            seq = [[], []] + seq
            last_one = seq[-1]
            last_two = seq[-2]
            return last_one if last_one else last_two

        ref_move, _ = self.ref_agent.act(copy.deepcopy(infoset))
        ref_move_type = get_move_type(ref_move)["type"]

        # These move types can't be played by this agent unless as a response.
        passive_type = [TYPE_13_4_2, TYPE_14_4_22, TYPE_9_SERIAL_PAIR,
                        TYPE_10_SERIAL_TRIPLE, TYPE_11_SERIAL_3_1, TYPE_12_SERIAL_3_2]

        rival_move = _get_rival_move(infoset.card_play_action_seq)
        rival_type = get_move_type(rival_move)["type"]

        filtered_actions = []
        pass_num = sum([len(a) == 0 for a in legal_actions])
        bomb_num = sum([_is_bomb(a) for a in legal_actions])
        large_num = sum([_has_large_card(a) for a in legal_actions])
        legal_num = len(legal_actions)
        mask_info = {
            "rival_type": [],
            "large_card": [],
            "bomb": [],
            "force_play": [],
            "ref_pass": False,
        }
        for a in legal_actions:
            a_type = get_move_type(a)["type"]
            # 1. remove passive move type if rival not play them.
            if rival_type not in passive_type and a_type in passive_type:
                mask_info["rival_type"].append(a)
                continue
            # 2. avoid play too many A/2/D/X if there are other actions.
            if legal_num > (large_num + pass_num) and _has_large_card(a):
                mask_info["large_card"].append(a)
                continue
            # 3. avoid bomb if there are other valid actions.
            if legal_num > (bomb_num + pass_num) and _is_bomb(a):
                mask_info["bomb"].append(a)
                continue
            # 4. when card left is <= 3, force play.
            if len(infoset.player_hand_cards) <= 3 and a_type == TYPE_0_PASS:
                mask_info["force_play"].append(a)
                continue
            # 5. use bomb unless ref agent use bomb.
            # if not _is_bomb(ref_agent_move) and _is_bomb(a):
            #     continue
            filtered_actions.append(a)
        # 6. pass if ref agent pass.
        if len(ref_move) == 0:
            mask_info["ref_pass"] = True
            filtered_actions = [[]]
        # If there is no action left, recover legal actions.
        if len(filtered_actions) == 0:
            filtered_actions = legal_actions
        print(mask_info)
        return filtered_actions

    def _sim_env_get_legal_actions(self, infoset, selected, legal_actions):
        if infoset.is_bid_phase:
            return [a[0] for a in infoset.legal_actions]
        else:
            results = set()
            for action in legal_actions:
                if action == selected:
                    results.add((0, 3))
                else:
                    action_counter = Counter(action)
                    selected_counter = Counter(selected)
                    left_counter = {
                        k: action_counter[k] - selected_counter[k]
                        for k in set(list(action_counter.keys()) + list(selected_counter.keys()))
                    }
                    if all([v >= 0 for v in left_counter.values()]):
                        for k, v in left_counter.items():
                            if v > 0:
                                results.add((v, k))
            return list(results)

    def _forward(self, infoset, selected, legal_actions):
        legal_actions = self._sim_env_get_legal_actions(infoset, selected, legal_actions)
        sim_obs = SimObservation(selected=selected, legal_actions=legal_actions)
        obs = Observation(infoset=infoset, sim_obs=sim_obs)
        nn_input = obs2input(obs, {})
        agent_order = list(nn_input.keys())[0]
        nn_input = nn_input[agent_order]
        nn_input = {k: torch.Tensor(v).unsqueeze(0) for k, v in nn_input.items()}
        nn_output = self.network(nn_input, argmax=self.argmax)
        nn_output = {agent_order: nn_output}
        action, _ = output2action(obs, nn_output, {})
        action, value = action
        return action, value


if __name__ == '__main__':
    from envs.game import GameEnv

    deck = []
    for i in range(3, 15):
        deck.extend([i for _ in range(4)])
    deck.extend([17 for _ in range(4)])
    deck.extend([20, 30])

    _deck = deck.copy()
    np.random.shuffle(_deck)
    card_play_data = {
        "first": _deck[3:20],
        "second": _deck[20:37],
        "third": _deck[37:54],
        "three_landlord_cards": _deck[0:3],
    }
    for key in card_play_data:
        card_play_data[key].sort()

    print(card_play_data)

    agent = LocalLevelAgent()
    players = {
        "first": agent,
        "second": agent,
        "third": agent,
    }

    game = GameEnv(players)
    game.card_play_init(card_play_data)

    while not game.game_over:
        game.step()
