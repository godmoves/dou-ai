"""A neural network mapping state to action and value."""
import torch
from ai.actions import BID_ACTION_CONFIG
from ai.actions import PLAY_ACTION_CONFIG
from ai.features import FEATURE_CONFIG
from utils import const


def robust_softmax(logits):
    """
    Compute the softmax of logits.
    这里的softmax能够处理logits中某一行全部为-torch.inf的情况, 对于这种情况算出的prob强制设为[1, 0,...],
    这样采样到的动作永远是第一个, 不会有机会采样到最后的动作, 避免触发一些业务相关的bug.

    """
    shape = logits.shape
    reshaped_logits = logits.view(-1, shape[-1])
    probs = torch.zeros_like(reshaped_logits)
    probs[:, 0] = 1.0
    mask = reshaped_logits.max(dim=-1)[0] != -torch.inf
    probs[mask] = torch.nn.functional.softmax(reshaped_logits[mask], dim=-1)
    probs = probs.reshape(*shape)
    return probs


class Categorical:
    def __init__(self, logits, temperature=1.0):
        self._logits = logits
        self._temperature = temperature

    @property
    def logits(self):
        return self._logits

    def sample(self):
        probs = robust_softmax(self._logits)
        assert probs.ndim == 2
        action = probs.multinomial(1).squeeze(1)
        return action.detach()


F = 256


class Residual(torch.nn.Module):
    def __init__(self, module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x):
        return x + self.module(x)


def residual_linear(h):
    return Residual(torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.ReLU()))


def residual_conv1d(h, kernel_size):
    return Residual(
        torch.nn.Sequential(torch.nn.Conv1d(h, h, kernel_size=kernel_size, padding="same"), torch.nn.ReLU())
    )


def build_encoder(input_size, output_size):
    return torch.nn.Sequential(
        torch.nn.Linear(input_size, output_size),
        torch.nn.ReLU(),
        torch.nn.Linear(output_size, output_size),
        torch.nn.ReLU(),
    )


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # encoder
        self.cls_token = torch.nn.Embedding(1, F).weight
        self.encoders = torch.nn.ModuleDict(
            {feature_name: build_encoder(feature_dim, F) for feature_name, feature_dim in FEATURE_CONFIG.items()}
        )

        # transformer
        self.transformer = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(F, nhead=4, dim_feedforward=F, batch_first=True, dropout=0), num_layers=3
        )

        # value
        self.value_head = torch.nn.Sequential(
            residual_linear(F), residual_linear(F), torch.nn.Linear(F, 1), torch.nn.Flatten(-2)
        )

        # action
        self.bid_action_head = torch.nn.Sequential(
            residual_linear(F), residual_linear(F), torch.nn.Linear(F, len(BID_ACTION_CONFIG[const.bid]))
        )
        self.play_action_heads = torch.nn.ModuleDict(
            {
                action_name: torch.nn.Sequential(
                    residual_linear(F), residual_linear(F), torch.nn.Linear(F, len(action_options))
                )
                for action_name, action_options in PLAY_ACTION_CONFIG.items()
            }
        )
        self.play_action_embeddings = torch.nn.ModuleDict(
            {
                action_name: torch.nn.Embedding(len(action_options), F)
                for action_name, action_options in PLAY_ACTION_CONFIG.items()
            }
        )

    def forward(self, obs, outputs_b=None, argmax=True):
        outputs = {}

        # encode
        features = {feature_name: encoder(obs[feature_name]) for feature_name, encoder in self.encoders.items()}

        # transformer
        feature_seq = torch.cat(list(features.values()), dim=1)
        feature_seq = torch.cat((self.cls_token.repeat(len(feature_seq), 1, 1), feature_seq), 1)
        feature_seq = self.transformer(feature_seq)  # [B, S, F]
        feature = feature_seq[:, 0]  # [B, F]

        # value
        value = self.value_head(feature)
        outputs[const.value] = value

        # bid actions
        bid_logits = self.bid_action_head(feature)

        # mask
        mask = obs[const.bid_mask]
        bid_logits = bid_logits - (1 - mask) * 1e12
        outputs[const.bid] = {const.logits: bid_logits}

        # sample
        bid_dist = Categorical(logits=bid_logits)
        if argmax:
            assert outputs_b is None
            bid = bid_logits.argmax()
        else:
            bid = outputs_b[const.bid][const.action] if outputs_b else bid_dist.sample()
        outputs[const.bid].update({const.action: bid})

        # autoregressive play actions
        B = feature.size(0)
        mask = obs[const.play_mask]
        for action_name in PLAY_ACTION_CONFIG:
            # decode
            action_logits = self.play_action_heads[action_name](feature)

            # mask
            action_mask = mask.flatten(2).any(-1).float() if len(mask.size()) > 2 else mask
            action_logits = action_logits - (1 - action_mask) * 1e12
            outputs[action_name] = {const.logits: action_logits}

            # sample
            action_dist = Categorical(logits=action_logits)
            if argmax:
                assert outputs_b is None
                action = action_logits.argmax()
            else:
                action = outputs_b[action_name][const.action] if outputs_b else action_dist.sample()
            outputs[action_name].update({const.action: action})

            # update
            feature = feature + self.play_action_embeddings[action_name](action)
            mask = mask[range(B), action]

        return outputs
