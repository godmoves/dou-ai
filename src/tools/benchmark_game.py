"""Multi-process GameEnv speed benchmark."""

import time
import multiprocessing as mp

import numpy as np

from envs.game import GameEnv
from evaluations.random_agent import RandomAgent

random_players = {
    "first": RandomAgent("random_first"),
    "second": RandomAgent("random_second"),
    "third": RandomAgent("random_third"),
}

deck = []
for i in range(3, 15):
    deck.extend([i for _ in range(4)])
deck.extend([17 for _ in range(4)])
deck.extend([20, 30])


def benchmark_game_mp(process_num=70, game_num=10000):
    pool = mp.Pool(process_num)
    for i in range(process_num):
        pool.apply_async(benchmark_game, args=(game_num,))
    pool.close()
    pool.join()


def benchmark_game(game_num=10000):
    game = GameEnv(random_players)

    start_time = time.time()
    total_frame = 0
    for i in range(game_num):
        _deck = deck.copy()
        np.random.shuffle(_deck)
        init_cards = {
            "first": _deck[3:20],
            "second": _deck[20:37],
            "third": _deck[37:54],
            "three_landlord_cards": _deck[0:3],
        }
        game.card_play_init(init_cards)

        while not game.game_over:
            game.step()
            total_frame += 1
        game.done()
        game.reset()

        if (i + 1) % 1000 == 0:
            time_used = time.time() - start_time
            speed = (i + 1) / time_used
            print("Run {} games / {} frames in {:.2f}s, speed {:.2f} game/s, {:.2f} frame/s".format(
                i + 1, total_frame, time_used, speed, total_frame / time_used))


if __name__ == "__main__":
    benchmark_game_mp(process_num=20, game_num=int(1e6))