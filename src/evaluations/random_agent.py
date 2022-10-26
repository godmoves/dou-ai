import random


class RandomAgent:
    def __init__(self, name="Random"):
        self.name = name

    def act(self, infoset):
        return random.choice(infoset.legal_actions), 0
