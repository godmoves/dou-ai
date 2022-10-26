import os

from evaluations.local_agent import LocalAgent


class MaxLocalAgent(object):
    def __init__(self, ckpt_dir=None, skip=80):
        self.name = "Ours"

        # load checkpoints
        ckpts = sorted(list(os.listdir(ckpt_dir)))[::skip]

        self.agents = [LocalAgent(ckpt_dir, ckpt) for ckpt in ckpts]

    def act(self, infoset, verbose=False):
        actions = []
        for agent in self.agents:
            a, v = agent.act(infoset)
            actions.append((a, v))
        values = [a[1] for a in actions]
        actions = [a[0] for a in actions]
        action_cnt = {}
        for a in actions:
            a = tuple(a)
            action_cnt[a] = action_cnt.get(a, 0) + 1
        if verbose:
            action_order = sorted(action_cnt.items(), key=lambda x: x[1], reverse=True)
            print(", ".join("{}: {}".format(a, n) for a, n in action_order))
        action = max(actions, key=actions.count)
        value = sum(values) / len(values)
        return action, value


if __name__ == '__main__':
    from envs.game import GameEnv

    init_cards = {
        "first": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 20, 30],
        "second": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10],
        "third": [11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 17],
        "three_landlord_cards": [17, 17, 17]
    }

    agent = MaxLocalAgent()
    players = {
        "first": agent,
        "second": agent,
        "third": agent,
    }

    game = GameEnv(players)
    game.card_play_init(init_cards)

    while not game.game_over:
        game.step()
