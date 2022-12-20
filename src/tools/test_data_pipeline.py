import os
import pickle
from queue import Queue

from evaluations.evaluate import mp_simulate, data_allocation_per_worker


def evaluate(agents, num_workers, use_bid):

    with open("/cephfs/HZ-AI/project/doudizhu/evaluation/eval_data_bid.pkl", "rb") as f:
        card_play_data_list = pickle.load(f)

    for card_play_data in data_allocation_per_worker(card_play_data_list, num_workers):
        q = Queue(5)
        mp_simulate(card_play_data, agents, q)


if __name__ == "__main__":
    # disable gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    evaluate(
        agents=["sample", "douzero_adp"],
        num_workers=30,
        use_bid=False
    )
