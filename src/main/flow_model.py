import os
import time

import torch
from ai.network import Network
from configs import config
from utils import math_utils
from utils import torch_utils
from utils.flow_utils import flow
from utils.torch_utils import hvd


class FlowModel(flow.Model):
    def __init__(self):
        super().__init__()
        self._init()

    def _init(self, state=None):
        self.network = Network()
        if state is not None:
            self.network.load_state_dict(state)

        self.network = torch_utils.to_cuda(self.network)
        # self.network = torch.jit.script(self.network)

    def get_weights(self):
        return [p.cpu().detach().numpy() for p in self.network.parameters()]

    @torch.no_grad()
    def set_weights(self, weights):
        for target_p, p in zip(self.network.parameters(), weights):
            target_p.copy_(torch.from_numpy(p))

    def load_weights(self, checkpoint_dir, checkpoint_filename=None):
        if checkpoint_filename is None:
            checkpoints = sorted(list(os.listdir(checkpoint_dir)))
            checkpoint_filename = checkpoints[-1] if len(checkpoints) else None
        if checkpoint_filename is None:
            print(f"Warning: no checkpoint in {checkpoint_dir}")
            return
        checkpoint = os.path.join(checkpoint_dir, checkpoint_filename)
        mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(checkpoint)))
        print(f"loading checkpoint: {checkpoint} (last modified time: {mtime})")
        super().load_weights(checkpoint_dir, checkpoint_filename)

    def __getstate__(self):
        return self.network.state_dict()

    def setstate_predict(self, state):
        self._init(state)
        self.network.requires_grad_(False)
        self.network.eval()

    def predict(self, batch_obs):
        states = torch_utils.to_tensor(batch_obs)
        outputs = self.network(states)
        return math_utils.deep_numpy(outputs)

    def setstate_learn(self, state):
        self._init(state)
        hvd.init()
        self.network.train()
        self.optimizer = hvd.DistributedOptimizer(
            torch.optim.Adam(self.network.parameters(), lr=config.algo_config.lr),
            named_parameters=self.network.named_parameters(),
        )
        self.lr_modifier = torch_utils.LRModifier(self.optimizer)

    def learn(self, batch):
        # TODO: PPO
        pass

    def set_config(self, config):
        self.set_weights(config["weights"])
