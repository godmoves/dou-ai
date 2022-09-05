import random
from dataclasses import dataclass

from envs.env import Env
from envs.game import InfoSet


@dataclass
class Observation:
    # info set of current game player
    infoset: InfoSet
    # selected cards
    selected: list
    # legal actions
    legal_actions: list
    # winner of the game (None: game not over)
    winner: str = None


class SimEnv:
    def __init__(self, env=None):
        super().__init__()
        if env is None:
            env = Env()
        self._env = env
        self._obs = None
        self.value = 0
        self.selected = []
        self.legal_action = None

    def reset(self, evaluation=False):
        assert len(self.selected) == 0, self.selected
        self._obs = self._env.reset(evaluation)
        obs = self.get_obs()

        # TODO(zrj): 春天!
        while obs.winner:
            obs = self.reset(evaluation)

        return obs

    def step(self, num, card, value=None):
        assert (num, card) in self.legal_action

        if value is not None:
            self.value = value

        if num == 0:
            self._obs = self._env.step(self.selected.copy(), self.value)
            self.value = 0
            self.selected.clear()
        else:
            self.selected.extend([card] * num)
            self.selected.sort()
        return self.get_obs()

    def get_obs(self) -> Observation:
        self.legal_action = self.get_legal_actions()
        obs = Observation(
            infoset=self._obs.infoset,
            winner=self._obs.winner,
            selected=self.selected,
            legal_actions=self.legal_action,
        )

        from configs import config

        # TODO(zrj): don't need to predict !
        if not config.online and len(obs.legal_actions) == 1 and obs.winner is None:
            return self.step(*obs.legal_actions[0])

        return obs

    def get_legal_actions(self):
        results = set()
        for action in self._obs.infoset.legal_actions:
            if action == self.selected:
                results.add((0, 3))
            else:
                from collections import Counter

                action_counter = Counter(action)
                selected_counter = Counter(self.selected)
                left_counter = {
                    k: action_counter[k] - selected_counter[k]
                    for k in set(list(action_counter.keys()) + list(selected_counter.keys()))
                }
                if all([v >= 0 for v in left_counter.values()]):
                    for k, v in left_counter.items():
                        if v > 0:
                            results.add((v, k))
        return list(results)


def small_test():
    from envs.game import EnvCard2RealCard

    env = SimEnv()
    obs = env.reset(evaluation=True)
    while not obs.winner:
        action = random.choice(obs.legal_actions)
        next_obs = env.step(*action)
        num, card = action
        print(
            "".join(
                [
                    f"{obs.infoset.player_position: <20}|",
                    f"{''.join([EnvCard2RealCard[j] for j in obs.infoset.all_handcards[obs.infoset.player_position]]): <25}|",
                    f"{''.join([EnvCard2RealCard[j] for j in obs.selected]): <15}|",
                    f"{num} {EnvCard2RealCard[card]: <3}|",
                    f"{str(len(obs.legal_actions)): <4}|",
                    f"{next_obs.winner}",
                ]
            )
        )
        obs = next_obs


if __name__ == "__main__":
    small_test()
