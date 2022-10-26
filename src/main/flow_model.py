import os
import time

import torch
from ai.actions import BID_ACTION_CONFIG
from ai.actions import PLAY_ACTION_CONFIG
from ai.network import Network
from configs import config
from torch.distributions import Categorical
from torch.distributions import kl_divergence
from utils import config_utils
from utils import const
from utils import flow_utils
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

    @flow_utils.timer
    @flow_utils.counter
    def learn(self, batch):
        # refresh config
        config_utils.refresh_config()
        self.lr_modifier.modify(config.algo_config.lr)

        self.optimizer.zero_grad()
        inputs, outputs_b, post_outputs, advantages = torch_utils.to_tensor(batch)

        # forward
        outputs = self.network(inputs, outputs_b)

        # value loss
        values_b = outputs_b[const.value]
        target_values = advantages + values_b
        values = outputs[const.value]
        value_loss = 0.5 * torch.square(values - target_values).mean()

        # policy loss
        kls = {}
        entropys = {}
        log_ratio = 0

        action_config = list(BID_ACTION_CONFIG.keys()) + list(PLAY_ACTION_CONFIG.keys())
        for action_name in action_config:
            valid_b = post_outputs[action_name][const.valid]
            action_b = outputs_b[action_name][const.action]

            dist = Categorical(logits=outputs[action_name][const.logits])
            dist_b = Categorical(logits=outputs_b[action_name][const.logits])

            log_ratio = log_ratio + (dist.log_prob(action_b) - dist_b.log_prob(action_b)).mul(valid_b)
            kls[action_name] = kl_divergence(dist_b, dist).mul(valid_b).mean()
            entropys[action_name] = dist.entropy().mul(valid_b).mean()

        kl = sum(kls.values())
        entropy = sum(entropys.values())
        ratio = log_ratio.exp()

        policy_loss = -torch.min(
            ratio * advantages,
            ratio.clip(1 - config.algo_config.ppo_clip, 1 + config.algo_config.ppo_clip) * advantages,
        ).mean()
        upper_clip_rate = ratio.gt(1 + config.algo_config.ppo_clip).float().mean()
        lower_clip_rate = ratio.lt(1 - config.algo_config.ppo_clip).float().mean()

        # backward
        loss = (
            config.algo_config.policy_coeff * policy_loss
            + config.algo_config.value_coeff * value_loss
            - config.algo_config.entropy_coeff * entropy
            + config.algo_config.kl_coeff * kl
        )
        loss.backward()
        self.optimizer.synchronize()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 40.0)
        with self.optimizer.skip_synchronize():
            self.optimizer.step()

        # summary
        flow_utils.merge_adder({"COUNTER/learned_replay": len(advantages)})
        flow.print(
            flow_utils.merge_scalar(
                {
                    "LEARN/loss": loss.item(),
                    "LEARN/policy_loss": policy_loss.item(),
                    "LEARN/value_loss": value_loss.item(),
                    "LEARN/kl": kl.item(),
                    "LEARN/entropy": entropy.item(),
                    "LEARN/advantage_mean": advantages.mean().item(),
                    "LEARN/advantage_L1norm": advantages.abs().mean().item(),
                    "LEARN/value_L1norm": values.abs().mean().item(),
                    "LEARN/ratio": ratio.mean().item(),
                    "LEARN/clip_rate_upper": upper_clip_rate.item(),
                    "LEARN/clip_rate_lower": lower_clip_rate.item(),
                    **{f"LEARN/kl_{k}": v.item() for k, v in kls.items()},
                    **{f"LEARN/entropy_{k}": v.item() for k, v in entropys.items()},
                    **{f"CONFIG/{k}": v for k, v in config_utils.config_dict(config.algo_config).items()},
                }
            )
        )

        # need_publish_weights
        return True

    def set_config(self, conf):
        self.set_weights(conf["weights"])
