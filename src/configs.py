class AlgoConfig:
    lr = 1e-4
    gamma = 0.995
    gae_lambda = 0.95
    ppo_clip = 0.1
    policy_coeff = 1.0
    value_coeff = 1.0
    entropy_coeff = 1e-4
    kl_coeff = 0.0


class ExpConfig:
    save_replay_rate = 0.0001
    base_log_dir = "/cephfs/doudizhu/logs/exp"
    load_model = None
    # load_model = ('/cephfs/doudizhu/logs/exp.xxx/appo_checkpoint/learner_cid_0', None)

    learner_per_gpu_ip = 2
    predictor_per_gpu_ip = 2
    actors_per_cpu_ip = 800
    actors_per_gpu_ip = 400
    envs_per_actor = 1

    max_data_reuse = 0
    replay_size = 1
    replay_per_batch = 5120 // replay_size
    fragment_size = 8
    # NOTE: the actual batch size for one GPU is: replay_size * replay_per_batch


class Config:
    online = False

    exp_config = ExpConfig
    algo_config = AlgoConfig


config = Config
