import os
import time
from collections import Counter

import numpy as np
import torch

from ai.actions import output2action
from ai.features import obs2input
from ai.onnx_network import Network
from envs.env import Observation
from envs.env import SimObservation
from tools.test_data_utils import *


class SampleAgent(object):
    def __init__(self, ckpt_path=None, argmax=True):
        self.name = "Ours"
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
        if checkpoint.endswith(".npz"):
            npz_file = np.load(checkpoint)
            weights = [npz_file[file] for file in npz_file]
            for target_p, p in zip(network.parameters(), weights):
                target_p.copy_(torch.from_numpy(p))
        else:
            weights = torch.load(checkpoint)
            for k, v in network.state_dict().items():
                network.state_dict()[k].copy_(weights[k])
        self.network = network.eval()

    def act(self, infoset):
        test_onnx_data_path = "test_onnx_data.json"
        dump_json_data(transforme_obs(infoset), test_onnx_data_path)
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
        dump_json_data(transforme_action_out(selected, value, infoset.is_bid_phase), test_onnx_data_path)
        return selected, value

    def _sim_env_get_legal_actions(self, infoset, selected):
        if infoset.is_bid_phase:
            return [a[0] for a in infoset.legal_actions]
        else:
            results = set()
            for action in infoset.legal_actions:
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

    agent = SampleAgent()
    players = {
        "first": agent,
        "second": agent,
        "third": agent,
    }

    game = GameEnv(players)
    game.card_play_init(init_cards)

    while not game.game_over:
        game.step()
