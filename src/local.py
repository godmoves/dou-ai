if __name__ == "__main__":
    from main.flow_env import FlowEnv
    from main.flow_run import flow_run
    from main.flow_model import FlowModel
    from utils import config_utils
    from configs import config

    config.exp_config.save_replay_rate = 1
    config_utils.save_config()
    env = FlowEnv.new()
    model = FlowModel()

    if config.exp_config.load_model:
        model.load_weights(*config.exp_config.load_model)

    flow_run(
        env=env,
        model=model,
        trajectory_num=1000,
        fragment_size=1,
    )
