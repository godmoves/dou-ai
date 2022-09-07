import random
from dataclasses import dataclass

import numpy as np
from envs.game import GameEnv
from envs.game import InfoSet

deck = []
for i in range(3, 15):
    deck.extend([i for _ in range(4)])
deck.extend([17 for _ in range(4)])
deck.extend([20, 30])


@dataclass
class SimObservation:
    # selected cards
    selected: list
    # legal actions
    legal_actions: list


@dataclass
class Observation:
    # info set of current game player
    infoset: InfoSet
    # winner of the game (None: game not over)
    winner: str = None
    # players' score
    player2score: str = None
    # sim_env observation
    sim_obs: SimObservation = None


class Env:
    def __init__(self):
        from evaluations import agent_list

        self.selfplay_players = {
            "landlord": DummyAgent("landlord"),
            "landlord_up": DummyAgent("landlord_up"),
            "landlord_down": DummyAgent("landlord_down"),
        }

        self.evaluation_players = [
            {
                "landlord": DummyAgent("landlord"),
                "landlord_up": agent_list.get_agent("douzero_adp", "landlord_up"),
                "landlord_down": agent_list.get_agent("douzero_adp", "landlord_down"),
            },
            {
                "landlord": agent_list.get_agent("douzero_adp", "landlord"),
                "landlord_up": DummyAgent("landlord_up"),
                "landlord_down": DummyAgent("landlord_down"),
            },
        ]

        self.players = {}
        self._env = GameEnv(self.players)

    def reset(self, evaluation=False) -> Observation:
        if evaluation:
            self.players.update(random.choice(self.evaluation_players))
        else:
            self.players.update(self.selfplay_players)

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

    def step(self, action, value=0) -> Observation:
        assert action in self._env.game_infoset.legal_actions
        self.players[self._env.acting_player_position].set_action(action, value)
        self._env.step()
        return self.get_obs()

    def get_obs(self) -> Observation:
        while type(self.players[self._env.acting_player_position]) is not DummyAgent and not self._env.game_over:
            self._env.step()

        from utils import flow_utils

        flow_utils.merge_adder({"COUNTER/env_step": 1})

        return Observation(
            infoset=self._env.game_infoset,
            winner=self._env.winner if self._env.game_over else None,
        )


class DummyAgent(object):
    def __init__(self, position):
        self.position = position
        self.action = None
        self.value = None
        self.name = "Ours"

    def act(self, infoset):
        assert self.action in infoset.legal_actions
        return self.action, self.value

    def set_action(self, action, value):
        self.action = action
        self.value = value


def small_test():
    from envs.game import EnvCard2RealCard

    env = Env()
    obs = env.reset(evaluation=True)
    while not obs.winner:
        action = random.choice(obs.infoset.legal_actions)
        next_obs = env.step(action)
        print(
            "".join(
                [
                    f"{obs.infoset.player_position: <20}",
                    f"{''.join([EnvCard2RealCard[j] for j in obs.infoset.all_handcards[obs.infoset.player_position]]): <25}",
                    f"{''.join([EnvCard2RealCard[j] for j in action]): <10}",
                    f"{next_obs.winner}",
                ]
            )
        )
        obs = next_obs


if __name__ == "__main__":
    small_test()
