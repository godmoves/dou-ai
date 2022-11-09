from envs.env import DummyAgent
from evaluations.douzero.douzero_agent import DouZeroAgent
from evaluations.our_agent import OurAgent
from evaluations.local_agent import LocalAgent
from evaluations.max_local_agent import MaxLocalAgent
from evaluations.random_agent import RandomAgent
from evaluations.rlcard_agent import RLCardAgent
try:
    # We use external perfectdou code base, because it has too many pre-compiled
    # files which are hard to be included in our project.
    from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent
except ImportError:
    PerfectDouAgent = None


def get_agent(agent_type, position):
    return {
        "our": OurAgent,
        "local_adp": lambda: LocalAgent(ckpt_path="/cephfs/HZ-AI/project/doudizhu/logs/exp.1664423454736984630/appo_checkpoint/learner_cid_0/checkpoint-1664698779665727034.npz"),
        "local_adp_cut": lambda: LocalAgent(ckpt_path="/cephfs/HZ-AI/project/doudizhu/logs/exp.1665996490510632165/appo_checkpoint/learner_cid_0/checkpoint-1666058280913913886.npz"),
        "local_adp_sample": lambda: LocalAgent(ckpt_path="/cephfs/HZ-AI/project/doudizhu/logs/exp.1664423454736984630/appo_checkpoint/learner_cid_0/checkpoint-1664698779665727034.npz", argmax=False),
        "local_wp": lambda: LocalAgent(ckpt_path="/cephfs/HZ-AI/project/doudizhu/logs/exp.1664287445663250724/appo_checkpoint/learner_cid_0/checkpoint-1664420172948296168.npz"),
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
