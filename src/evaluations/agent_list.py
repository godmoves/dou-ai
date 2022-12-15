from configs import OnlineConfig
from envs.env import DummyAgent
from evaluations.douzero.douzero_agent import DouZeroAgent
from evaluations.our_agent import OurAgent
from evaluations.local_agent import LocalAgent
from evaluations.sample_agent import SampleAgent
from evaluations.local_mask_agent import LocalMaskAgent
from evaluations.max_local_agent import MaxLocalAgent
from evaluations.random_agent import RandomAgent
from evaluations.rlcard_agent import RLCardAgent


# Online model config
config = OnlineConfig().config["config"]


def get_agent(agent_type):
    return {
        "our": OurAgent,
        "sample": lambda: SampleAgent(ckpt_path=config["adp_model_path"]),
        "local_adp": lambda: LocalAgent(ckpt_path=config["adp_model_path"]),
        "local_adp_cut": lambda: LocalAgent(ckpt_path=config["adp_cut_model_path"]),
        "local_adp_sample": lambda: LocalAgent(ckpt_path=config["adp_model_path"], argmax=False),
        "local_wp": lambda: LocalAgent(ckpt_path=config["wp_model_path"]),
        "local_adp_lv0": lambda: LocalMaskAgent(ckpt_path=config["adp_lv0_model_path"]),
        "maxlocal": MaxLocalAgent,
        "random": RandomAgent,
        "dummy": DummyAgent,
        "rlcard": RLCardAgent,
        "douzero_sl": lambda: DouZeroAgent("/cephfs/HZ-AI/project/doudizhu/evaluation/sl/{}.ckpt"),
        "douzero_wp": lambda: DouZeroAgent("/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_WP/{}.ckpt"),
        "douzero_adp": lambda: DouZeroAgent("/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_ADP/{}.ckpt"),
        "douzero_resnet": lambda: DouZeroAgent("/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_resnet/resnet_{}.ckpt"),
    }[agent_type]()
