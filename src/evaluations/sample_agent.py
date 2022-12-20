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
from evaluations.local_level_agent import LocalLevelAgent


class SampleAgent(LocalLevelAgent):
    def __init__(self, ckpt_path=None, argmax=True):
        self.level = 5
        super().__init__(argmax=True, level=self.level)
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
        self.test_onnx_data_path = f"test_onnx_data_{self.level}.json"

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
        sample_data = True
        if sample_data:
            self.save_data(transforme_obs(infoset, self.level))
            selected = []
            nn_input = self.get_net_input(infoset, selected)
            self.save_data(transforme_input(nn_input))
            selected, value = super().act(infoset)
            self.save_data(transforme_action_out(selected, value, infoset.is_bid_phase))
            return selected, value
        else:
            given_infoset_obs = parse_infoset()
            selected = []
            nn_input = self.get_net_input(given_infoset_obs, selected)
            selected, value = super().act(given_infoset_obs)
            return selected, value
            

    def get_net_input(self, infoset, selected):
        legal_actions = self._sim_env_get_legal_actions(infoset, selected, infoset.legal_actions)
        sim_obs = SimObservation(selected=selected, legal_actions=legal_actions)
        obs = Observation(infoset=infoset, sim_obs=sim_obs)
        nn_input = obs2input(obs, {})
        agent_order = list(nn_input.keys())[0]
        nn_input = nn_input[agent_order]
        return nn_input
    
    def save_data(self, data):
        dump_json_data(data, self.test_onnx_data_path)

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
