import copy
import multiprocessing as mp
import os
import pickle
import sys

import torch

from envs.game import GameEnv
from evaluations import agent_list
from tqdm import tqdm
from utils.flow_utils import flow


# NOTE: skip print in envs and agents !
stdout = sys.stdout
sys.stdout = open("/dev/null", "w")
flow.print = lambda s, *args, **kwargs: None

# speed up NN forward
torch.set_num_threads(1)


def mp_simulate(card_play_data_list, agents, q, use_bid):
    agent2players = {}
    for agent in agents:
        agent2players[agent] = {
            position: agent_list.get_agent(agent, position) for position in ["landlord", "landlord_up", "landlord_down"]
        }
    for agent in ["local_adp", "dummy"]:
        agent2players[agent] = {
            position: agent_list.get_agent(agent, position) for position in ["landlord", "landlord_up", "landlord_down"]
        }

    for card_play_data in card_play_data_list:
        for flag in (-1, 0):
            # flag: | -1: agent[0] as landlord | 0: agent[1] as landlord |
            players = {
                position: agent2players[agents[flag + int(position == "landlord")]][position]
                for position in ["landlord", "landlord_up", "landlord_down"]
            }
            if use_bid:
                players.update({
                    order: agent2players["local_adp"]["landlord"] for order in ["first", "second", "third"]
                })
            else:
                players.update({
                    order: agent2players["dummy"]["landlord"] for order in ["first", "second", "third"]
                })
                players["first"].set_action([3], 0)

            env = GameEnv(players)
            env.card_play_init(copy.deepcopy(card_play_data))
            while not env.game_over:
                env.step()
            env.done()

            q.put(
                (
                    bool(flag + 1) ^ (env.winner == "landlord"),  # whether agent[0] wins.
                    (int(flag == -1) * 2 - 1) * env.landlord_score,  # agent[0]'s score.
                )
            )


def data_allocation_per_worker(card_play_data_list, num_workers):
    card_play_data_list_each_worker = [[] for k in range(num_workers)]
    for idx, data in enumerate(card_play_data_list):
        card_play_data_list_each_worker[idx % num_workers].append(data)
    return card_play_data_list_each_worker


def evaluate(agents, num_workers, use_bid):
    print(agents, file=stdout)

    with open("/cephfs/HZ-AI/project/doudizhu/evaluation/eval_data_bid.pkl", "rb") as f:
        card_play_data_list = pickle.load(f)

    # multiprocess running
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    processes = []
    for card_play_data in data_allocation_per_worker(card_play_data_list, num_workers):
        p = ctx.Process(target=mp_simulate, args=(card_play_data, agents, q, use_bid))
        p.start()
        processes.append(p)

    # summary
    agent0_wins = 0
    agent0_scores = 0
    tqdm_range = tqdm(range(1, 1 + 2 * len(card_play_data_list)))
    for i in tqdm_range:
        result = q.get()
        agent0_wins += result[0]
        agent0_scores += result[1]

        tqdm_range.set_postfix({"WP": f"{agent0_wins / i:.4f}", "ADP": f"{agent0_scores / i:.4f}"})


if __name__ == "__main__":
    # disable gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    evaluate(
        agents=["local_adp", "douzero_adp"],
        num_workers=30,
        use_bid=False
    )
