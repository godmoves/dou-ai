from multiprocessing import Lock

import numpy as np
from configs import config
from utils import const
from utils import flow_utils


def lock(fn):
    def _fn(self, *args, **kwargs):
        try:
            self._lock.acquire()
            return fn(self, *args, **kwargs)
        finally:
            self._lock.release()

    return _fn


class ReplayBuffer:
    def __init__(self, item_len) -> None:
        super().__init__()
        self._lock = Lock()
        self.agent2buffer = {}
        self.agent2fragment = {}
        self.item_len = item_len

    @lock
    def pop_fragment(self, agent_name):
        fragments = self.agent2fragment.setdefault(agent_name, [])
        if fragments:
            return fragments.pop(0)
        else:
            return []

    @lock
    def put_item(self, agent2item: dict, new_transition=False):
        for agent, item in agent2item.items():
            buffer = self.agent2buffer.setdefault(agent, [])
            if new_transition:
                assert not buffer or len(buffer[-1]) == self.item_len
                buffer.append([item])
            else:
                if buffer and len(buffer[-1]) < self.item_len:
                    buffer[-1].append(item)
                else:
                    pass  # NOTE: skip item ! TODO(zrj): check

            if buffer and len(buffer[-1]) == self.item_len:
                self._make_fragment(agent)

    def _make_fragment(self, agent_name):
        ######################## fragment_size trigger ########################
        # if len(self.agent2buffer[agent_name]) < config.exp_config.fragment_size + 1:
        #     return
        # assert len(self.agent2buffer[agent_name]) == config.exp_config.fragment_size + 1
        # replay = self.agent2buffer[agent_name][: config.exp_config.fragment_size]
        # self.agent2buffer[agent_name] = self.agent2buffer[agent_name][config.exp_config.fragment_size :]
        # next_value = self.agent2buffer[agent_name][0][1][const.value]

        ######################## done trigger ########################
        replay = self.agent2buffer[agent_name]
        if not replay[-1][-1]:
            return
        self.agent2buffer[agent_name] = []
        next_value = 0

        # compute advantage
        batch = []
        advantage = 0
        for transition in reversed(replay):
            inputs, outputs, post_outputs, reward, done = transition

            # GAE
            value = outputs[const.value]
            delta = reward + (1 - done) * config.algo_config.gamma * next_value - value
            advantage = delta + (1 - done) * config.algo_config.gamma * config.algo_config.gae_lambda * advantage

            # update
            next_value = value

            # put in batch  (NOTE: should be nested np.array when returned to FLOW.)
            batch.append([inputs, outputs, post_outputs, np.asarray(advantage, np.float)])

        self.agent2fragment.setdefault(agent_name, []).append(batch)

        # summary
        flow_utils.merge_adder({"COUNTER/popped_replay": len(batch)})
