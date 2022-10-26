import random

from envs.env import Env
from envs.env import Observation
from envs.env import SimObservation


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

    def step(self, action, value=None):
        assert action in self.legal_action

        if value is not None:
            self.value = value

        if self._obs.infoset.is_bid_phase:
            self._step_bid_action(action, value=self.value)
        else:
            self._step_play_action(action, value=self.value)

        return self.get_obs()

    def get_obs(self) -> Observation:
        self.legal_action = self.get_legal_actions()

        obs = self._obs
        obs.sim_obs = SimObservation(selected=self.selected, legal_actions=self.legal_action)

        from configs import config

        # TODO(zrj): don't need to predict !
        if (
            not config.online
            and len(obs.sim_obs.legal_actions) == 1
            and obs.winner is None
            and random.random() < config.exp_config.skip_unnecessary_obs_rate
        ):  # NOTE: train value-prediction !
            return self.step(obs.sim_obs.legal_actions[0])

        return obs

    def get_legal_actions(self):
        if self._obs.infoset.is_bid_phase:
            return self._get_bid_legal_actions()
        else:
            return self._get_play_legal_actions()

    def _step_bid_action(self, action, value):
        bid = action
        self._obs = self._env.step([bid], value)

    def _step_play_action(self, action, value):
        num, card = action

        if num == 0:
            self._obs = self._env.step(self.selected.copy(), value)
            self.value = 0
            self.selected.clear()
        else:
            self.selected.extend([card] * num)
            self.selected.sort()

    def _get_bid_legal_actions(self):
        return [a[0] for a in self._obs.infoset.legal_actions]

    def _get_play_legal_actions(self):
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
    from envs.game_utils import EnvCard2RealCard

    env = SimEnv()
    obs = env.reset(evaluation=True)
    while not obs.winner:
        action = random.choice(obs.sim_obs.legal_actions)
        next_obs = env.step(*action)
        num, card = action
        print(
            "".join(
                [
                    f"{obs.infoset.player_position: <20}|",
                    f"{''.join([EnvCard2RealCard[j] for j in obs.infoset.all_handcards[obs.infoset.player_position]]): <25}|",
                    f"{''.join([EnvCard2RealCard[j] for j in obs.sim_obs.selected]): <15}|",
                    f"{num} {EnvCard2RealCard[card]: <3}|",
                    f"{str(len(obs.sim_obs.legal_actions)): <4}|",
                    f"{next_obs.winner}",
                ]
            )
        )
        obs = next_obs


if __name__ == "__main__":
    small_test()
