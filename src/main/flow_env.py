from copy import deepcopy
from queue import Empty
from queue import Queue
from threading import Thread

from main.main_loop import loop
from main.replay_buffer import ReplayBuffer
from utils import flow_utils
from utils.flow_utils import flow

flow.Environment.__init__ = lambda *args, **kwargs: None


class FlowEnv(flow.Environment):
    @staticmethod
    def new(env=None):
        return FlowEnv(
            flow.EnvironmentDescriptor(
                node_id=0,
                num_envs_on_this_node=1,
                num_envs_on_this_actor=1,
                environment_id_on_this_node=0,
                environment_id_on_this_actor=0,
                environment_id_on_this_task=0,
                environment_creator_user_args=None,
            ),
            env=env,
        )

    def __init__(self, environment_descriptor, env=None):
        super().__init__(environment_descriptor)
        self.input_Q = Queue()
        self.output_Q = Queue()
        self.replay_buffer = ReplayBuffer(5)

        self.loop_thread = ErrorThread(
            target=lambda: loop(self.input_Q, self.output_Q, self.replay_buffer, env), daemon=True
        )
        self.loop_thread.start()

    def reset(self):
        pass

    def observe(self):
        while True:
            try:
                return self.input_Q.get(timeout=1)
            except Empty:
                pass

            if not self.loop_thread.is_alive():
                raise self.loop_thread.error

    @flow_utils.counter
    def step(self, agent_name, output):
        self.output_Q.put((agent_name, deepcopy(output)))
        return []

    def enhance_fragment(self, agent_name, fragments):
        fragments.clear()
        fragments.extend(self.replay_buffer.pop_fragment(agent_name))

    def set_config(self, conf):
        pass


class ErrorThread(Thread):
    def __init__(self, target, daemon=False):
        super().__init__(daemon=daemon)
        self.target = target
        self.error = None

    def run(self) -> None:
        try:
            self.target()
        except Exception as e:
            self.error = e
