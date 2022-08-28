from copy import deepcopy
from queue import Empty
from queue import Queue
from threading import Thread

from configs import config
from main.main_loop import loop
from main.replay_buffer import ReplayBuffer
from utils.flow_utils import flow

flow.Environment.__init__ = lambda *args, **kwargs: None


class FlowEnv(flow.Environment):
    @staticmethod
    def new(env_id=0):
        return FlowEnv(
            flow.EnvironmentDescriptor(
                node_id=0,
                num_envs_on_this_node=1,
                num_envs_on_this_actor=1,
                environment_id_on_this_node=env_id,
                environment_id_on_this_actor=0,
                environment_creator_user_args=None,
            )
        )

    def __init__(self, environment_descriptor):
        super().__init__(environment_descriptor)
        self.input_Q = Queue()
        self.output_Q = Queue()
        self.replay_buffer = ReplayBuffer(5)

        self.loop_thread = ErrorThread(target=loop, args=(self.input_Q, self.output_Q, self.replay_buffer))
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

    def step(self, agent_name, output):
        self.output_Q.put((agent_name, deepcopy(output)))
        return []

    def enhance_fragment(self, agent_name, fragments):
        fragments.clear()
        if self.replay_buffer.get_replay_size(agent_name) == config.exp_config.fragment_size:
            fragments.extend(self.replay_buffer.pop_replay(agent_name))

            # TODO(zrj): GAE

    def set_config(self, conf):
        pass


class ErrorThread(Thread):
    def __init__(self, target, args):
        super().__init__()
        self.target = target
        self.args = args
        self.error = None

    def run(self) -> None:
        try:
            self.target(*self.args)
        except Exception as e:
            self.error = e
