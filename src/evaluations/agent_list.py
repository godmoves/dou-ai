from configs import OnlineConfig
from envs.env import DummyAgent
from evaluations.douzero.douzero_agent import DouZeroAgent
from evaluations.our_agent import OurAgent
from evaluations.local_agent import LocalAgent
from evaluations.local_mask_agent import LocalMaskAgent
from evaluations.max_local_agent import MaxLocalAgent
from evaluations.random_agent import RandomAgent
from evaluations.rlcard_agent import RLCardAgent
try:
    # We use external perfectdou code base, because it has too many pre-compiled
    # files which are hard to be included in our project.
    from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent
except ImportError:
    PerfectDouAgent = None


# Online model config
config = OnlineConfig().config["config"]


def get_agent(agent_type, position):
    return {
        "our": OurAgent,
        "local_adp": lambda: LocalAgent(ckpt_path=config["adp_model_path"]),
        "local_adp_cut": lambda: LocalAgent(ckpt_path=config["adp_cut_model_path"]),
        "local_adp_sample": lambda: LocalAgent(ckpt_path=config["adp_model_path"], argmax=False),
        "local_wp": lambda: LocalAgent(ckpt_path=config["wp_model_path"]),
        "local_adp_lv0": lambda: LocalMaskAgent(ckpt_path=config["adp_lv0_model_path"]),
        "maxlocal": MaxLocalAgent,
        "random": RandomAgent,
        "dummy": lambda: DummyAgent(position),
        "rlcard": lambda: RLCardAgent(position),
        "douzero_sl": lambda: DouZeroAgent(position, f"/cephfs/HZ-AI/project/doudizhu/evaluation/sl/{position}.ckpt"),
        "douzero_wp": lambda: DouZeroAgent(position, f"/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_WP/{position}.ckpt"),
        "douzero_adp": lambda: DouZeroAgent(position, f"/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_ADP/{position}.ckpt"),
        "douzero_resnet": lambda: DouZeroAgent(position, f"/cephfs/HZ-AI/project/doudizhu/evaluation/douzero_resnet/resnet_{position}.ckpt"),
        "perfectdou": lambda: PerfectDouAgent(position),
    }[agent_type]()
