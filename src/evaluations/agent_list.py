from evaluations.douzero.douzero_agent import DouZeroAgent
from evaluations.our_agent import OurAgent
from evaluations.random_agent import RandomAgent
from evaluations.rlcard_agent import RLCardAgent


def get_agent(agent_type, position):
    return {
        "our": OurAgent,
        "random": RandomAgent,
        "rlcard": lambda: RLCardAgent(position),
        "douzero_sl": lambda: DouZeroAgent(position, f"/cephfs/doudizhu/evaluation/sl/{position}.ckpt"),
        "douzero_wp": lambda: DouZeroAgent(position, f"/cephfs/doudizhu/evaluation/douzero_WP/{position}.ckpt"),
        "douzero_adp": lambda: DouZeroAgent(position, f"/cephfs/doudizhu/evaluation/douzero_ADP/{position}.ckpt"),
    }[agent_type]()
