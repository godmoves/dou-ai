class AlgoConfig:
    lr = 1e-4
    gamma = 1.0
    gae_lambda = 0.95
    ppo_clip = 0.1
    policy_coeff = 1.0
    value_coeff = 1.0
    entropy_coeff = 1e-4
    kl_coeff = 0.0


class OnlineConfig:
    def __init__(self) -> None:
        self.config = None
        self._reload()

    def _reload(self):
        import pytoml as toml
        import os
        BASE_DIR = os.path.abspath(os.path.dirname(__file__))
        CONFIG_DIR = os.path.join(BASE_DIR, "../config")
        config_path = os.path.join(CONFIG_DIR, "online.toml")
        with open(config_path, "rb") as config:
            self.config = toml.load(config)


class ExpConfig:
    base_log_dir = "/doudizhu/experiments/exp"
    load_model = None
    # load_model = ('/cephfs/doudizhu/logs/exp.1664010087384711406/appo_checkpoint/learner_cid_0', None)

    learner_per_gpu_ip = 2
    predictor_per_gpu_ip = 2
    actors_per_cpu_ip = 800
    actors_per_gpu_ip = 400
    envs_per_actor = 1

    max_data_reuse = 0
    replay_size = 1
    replay_per_batch = 10000 // replay_size
    fragment_size = 8
    # NOTE: the actual batch size for one GPU is: replay_size * replay_per_batch

    # the rate of evaluating model during training
    evaluation_rate = 0.01
    # the rate of skipping unnecessary obs (with only one legal action) in sim_env
    skip_unnecessary_obs_rate = 0.99
    # reward type, wp or adp
    reward_type = "wp"


class Config:
    online = False

    exp_config = ExpConfig
    algo_config = AlgoConfig


config = Config
