class ReplayBuffer:
    def __init__(self, item_len) -> None:
        super().__init__()
        self.agent2buffer = {}
        self.item_len = item_len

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

    def get_replay_size(self, agent_name):
        return len(self.agent2buffer[agent_name]) - 1

    def pop_replay(self, agent_name):
        replay = self.agent2buffer[agent_name][:-1]
        self.agent2buffer[agent_name] = self.agent2buffer[agent_name][-1:]
        return replay
