import random

import numpy as np
from envs.game import GameEnv

deck = []
for i in range(3, 15):
    deck.extend([i for _ in range(4)])
deck.extend([17 for _ in range(4)])
deck.extend([20, 30])


class Env:
    def __init__(self):
        self.players = {}
        for position in ["landlord", "landlord_up", "landlord_down"]:
            self.players[position] = DummyAgent(position)
        self._env = GameEnv(self.players)

    def reset(self):
        self._env.reset()

        # Randomly shuffle the deck
        _deck = deck.copy()
        np.random.shuffle(_deck)
        card_play_data = {
            "landlord": _deck[:20],
            "landlord_up": _deck[20:37],
            "landlord_down": _deck[37:54],
            "three_landlord_cards": _deck[17:20],
        }
        for key in card_play_data:
            card_play_data[key].sort()

        # Initialize the cards
        self._env.card_play_init(card_play_data)
        return self.get_obs()

    def step(self, action):
        assert action in self._env.game_infoset.legal_actions
        self.players[self._env.acting_player_position].set_action(action)
        self._env.step()
        return self.get_obs()

    def get_obs(self):
        return {
            "data": self._env.game_infoset,
            "winner": self._env.game_over and self._env.winner,
        }


class DummyAgent(object):
    def __init__(self, position):
        self.position = position
        self.action = None

    def act(self, infoset):
        assert self.action in infoset.legal_actions
        return self.action

    def set_action(self, action):
        self.action = action


def small_test():
    from envs.game import EnvCard2RealCard

    env = Env()
    obs = env.reset()
    while not obs["winner"]:
        action = random.choice(obs["data"].legal_actions)
        next_obs = env.step(action)
        print(
            "".join(
                [
                    f"{obs['data'].player_position: <20}",
                    f"{''.join([EnvCard2RealCard[j] for j in obs['data'].all_handcards[obs['data'].player_position]]): <25}",
                    f"{''.join([EnvCard2RealCard[j] for j in action]): <10}",
                    f"{next_obs['winner']}",
                ]
            )
        )
        obs = next_obs


if __name__ == "__main__":
    small_test()
