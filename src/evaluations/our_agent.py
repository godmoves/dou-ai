import os
import queue

from envs.env import Observation


class DummyEnv:
    def __init__(self):
        self.obs_Q = queue.Queue()
        self.action_Q = queue.Queue()

    def reset(self, *_):
        return self.obs_Q.get()

    def step(self, action, value):
        self.action_Q.put((action, value))
        return self.obs_Q.get()


class OurAgent:
    def __init__(self):
        self.name = "Ours"

        import threading
        import torch
        from configs import config
        from envs.sim_env import SimEnv
        from main.flow_env import FlowEnv
        from main.flow_run import flow_run
        from main.flow_model import FlowModel

        torch.set_num_threads(1)
        self.dummy_env = DummyEnv()
        config.online = True
        config.exp_config.save_replay_rate = 0
        env = FlowEnv.new(SimEnv(env=self.dummy_env))
        model = FlowModel()
        model.load_weights(os.environ["OUR_MODEL_DIR"])

        threading.Thread(
            target=lambda: flow_run(
                env=env,
                model=model,
                trajectory_num=1000000,
            ),
            daemon=True,
        ).start()

    def act(self, infoset):
        self.dummy_env.obs_Q.put(
            Observation(
                infoset=infoset,
            )
        )
        return self.dummy_env.action_Q.get()

    def done(self, infoset, winner):
        self.dummy_env.obs_Q.put(Observation(infoset=infoset, winner=winner))
