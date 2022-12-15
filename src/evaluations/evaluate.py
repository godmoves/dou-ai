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


def mp_simulate(card_play_data_list, agents, q):
    agent2players = {agent: agent_list.get_agent(agent) for agent in agents}

    for card_play_data in card_play_data_list:
        for flag in (-1, 0):
            # flag: | -1: agent[0] as second | 0: agent[1] as second |
            players = {
                order: agent2players[agents[flag + int(order == "second")]]
                for order in ["first", "second", "third"]
            }

            env = GameEnv(players)
            env.card_play_init(copy.deepcopy(card_play_data))
            landlord_order = None
            while not env.game_over:
                if not env.game_infoset.is_bid_phase and len(env.card_play_action_seq) == 0:
                    # this is the first card play action.
                    # we need to change player according to the bid result.
                    landlord_order = env.game_infoset.player_position_to_order["landlord"]
                    if landlord_order == "first":
                        players["landlord_up"] = players["second"]
                    elif landlord_order == "third":
                        players["landlord_down"] = players["second"]
                env.step()
            env.done()

            draw = landlord_order is None
            if flag == -1:
                agent0_role = "landlord" if landlord_order == "second" else "peasant"
            else:
                agent0_role = "peasant" if landlord_order == "second" else "landlord"
            agent0_win = (agent0_role != "landlord") ^ (env.winner == "landlord")
            agent0_win = agent0_win and not draw
            agent0_score = env.landlord_score if agent0_role == "landlord" else -env.landlord_score

            q.put(
                (
                    agent0_win,  # whether agent[0] wins.
                    agent0_score,  # agent[0]'s score.
                    draw,  # game is a draw
                )
            )


def data_allocation_per_worker(card_play_data_list, num_workers):
    card_play_data_list_each_worker = [[] for k in range(num_workers)]
    for idx, data in enumerate(card_play_data_list):
        card_play_data_list_each_worker[idx % num_workers].append(data)
    return card_play_data_list_each_worker


def evaluate(agents, num_workers):
    print(agents, file=stdout)

    with open("/cephfs/HZ-AI/project/doudizhu/evaluation/eval_data_bid.pkl", "rb") as f:
        card_play_data_list = pickle.load(f)

    # multiprocess running
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    processes = []
    for card_play_data in data_allocation_per_worker(card_play_data_list, num_workers):
        p = ctx.Process(target=mp_simulate, args=(card_play_data, agents, q))
        p.start()
        processes.append(p)

    # summary
    agent0_wins = 0
    agent0_scores = 0
    draw = 0
    tqdm_range = tqdm(range(1, 1 + 2 * len(card_play_data_list)))
    for i in tqdm_range:
        result = q.get()
        agent0_wins += result[0]
        agent0_scores += result[1]
        draw += result[2]

        tqdm_range.set_postfix({"WP": f"{agent0_wins * 100 / i:.2f}", "ADP": f"{agent0_scores / i:.4f}", "DRAW": f"{draw * 100 / i:.2f}"})

    print("{:.2f}% ({:.4f}, D={:.2f}%)".format(agent0_wins * 100 / i, agent0_scores / i, draw * 100 / i), file=stdout)


if __name__ == "__main__":
    # disable gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    evaluate(
        agents=["local_wp", "douzero_adp"],
        num_workers=30,
    )
