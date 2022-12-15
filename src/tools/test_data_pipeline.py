import os
import copy
import pickle

from envs.game import GameEnv
from evaluations import agent_list


def mp_simulate(card_play_data_list, agents, use_bid):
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

            return  (bool(flag + 1) ^ (env.winner == "landlord"), \
                (int(flag == -1) * 2 - 1) * env.landlord_score)  # whether agent[0] wins, agent[0]'s score.
            

def data_allocation_per_worker(card_play_data_list, num_workers):
    card_play_data_list_each_worker = [[] for k in range(num_workers)]
    for idx, data in enumerate(card_play_data_list):
        card_play_data_list_each_worker[idx % num_workers].append(data)
    return card_play_data_list_each_worker


def evaluate(agents, num_workers, use_bid):

    with open("/cephfs/HZ-AI/project/doudizhu/evaluation/eval_data_bid.pkl", "rb") as f:
        card_play_data_list = pickle.load(f)

    for card_play_data in data_allocation_per_worker(card_play_data_list, num_workers):
        mp_simulate(card_play_data, agents, use_bid)


if __name__ == "__main__":
    # disable gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    evaluate(
        agents=["sample", "douzero_adp"],
        num_workers=30,
        use_bid=False
    )
