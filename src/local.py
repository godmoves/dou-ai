if __name__ == "__main__":
    from main.flow_env import FlowEnv
    from main.flow_run import flow_run
    from main.flow_model import FlowModel

    env = FlowEnv.new()
    model = FlowModel()

    flow_run(
        env=env,
        model=model,
        trajectory_num=1000,
    )
