import os
import time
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


class LocalMaskAgent(object):
    """Local agent with some rules added to avoid bad behaviour."""

    def __init__(self, ckpt_path=None, argmax=True):
        self.name = "LocalMaskAgent"
        self.argmax = argmax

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

        # A reference agent for mask irrational moves.
        config = OnlineConfig().config["config"]
        self.ref_agent = LocalAgent(ckpt_path=config["adp_lv5_model_path"])

    def act(self, infoset):
        selected = []
        while True:
            action, value = self._forward(infoset, selected)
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

    def _mask_irrational_actions(self, infoset):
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

        # These move types can't be played by this agent unless as a responce.
        passive_type = [TYPE_13_4_2, TYPE_14_4_22, TYPE_9_SERIAL_PAIR,
                        TYPE_10_SERIAL_TRIPLE, TYPE_11_SERIAL_3_1, TYPE_12_SERIAL_3_2]

        rival_move = _get_rival_move(infoset.card_play_action_seq)
        rival_type = get_move_type(rival_move)["type"]

        ref_move, _ = self.ref_agent.act(infoset)
        ref_move_type = get_move_type(ref_move)["type"]

        filtered_actions = []
        pass_num = sum([len(a) == 0 for a in infoset.legal_actions])
        bomb_num = sum([_is_bomb(a) for a in infoset.legal_actions])
        large_num = sum([_has_large_card(a) for a in infoset.legal_actions])
        legal_num = len(infoset.legal_actions)
        for a in infoset.legal_actions:
            a_type = get_move_type(a)["type"]
            # 1. remove passive move type if rival not play them.
            if rival_type not in passive_type and a_type in passive_type:
                continue
            # 2. avoid play too many A/2/D/X if there are other actions.
            if legal_num > (large_num + pass_num) and _has_large_card(a):
                continue
            # 3. avoid bomb if there are other valid actions.
            if legal_num > (bomb_num + pass_num) and _is_bomb(a):
                continue
            # 4. when card left is <= 3, force play.
            if len(infoset.player_hand_cards) <= 3 and a_type == TYPE_0_PASS:
                continue
            # 5. use bomb unless bid agent use bomb.
            # if not _is_bomb(bid_agent_move) and _is_bomb(a):
            #     continue
            filtered_actions.append(a)
        # 6. pass if bid agent pass.
        if len(ref_move) == 0:
            filtered_actions = [[]]
        # If there is no action left, recover legal actions.
        if len(filtered_actions) == 0:
            filtered_actions = infoset.legal_actions
        return filtered_actions


    def _sim_env_get_legal_actions(self, infoset, selected):
        if infoset.is_bid_phase:
            return [a[0] for a in infoset.legal_actions]
        else:
            results = set()
            for action in self._mask_irrational_actions(infoset):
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

    def _forward(self, infoset, selected):
        legal_actions = self._sim_env_get_legal_actions(infoset, selected)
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

    init_cards = {
        "first": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 20, 30],
        "second": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10],
        "third": [11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 17],
        "three_landlord_cards": [17, 17, 17]
    }

    agent = LocalAgent()
    players = {
        "first": agent,
        "second": agent,
        "third": agent,
    }

    game = GameEnv(players)
    game.card_play_init(init_cards)

    while not game.game_over:
        game.step()
