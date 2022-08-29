"""A neural network mapping state to action and value."""
import torch
from ai.actions import ACTION_CONFIG
from ai.features import FEATURE_CONFIG
from torch.distributions import Categorical
from utils import const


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
        self.action_heads = torch.nn.ModuleDict(
            {
                action_name: torch.nn.Sequential(
                    residual_linear(F), residual_linear(F), torch.nn.Linear(F, len(action_options))
                )
                for action_name, action_options in ACTION_CONFIG.items()
            }
        )
        self.action_embeddings = torch.nn.ModuleDict(
            {
                action_name: torch.nn.Embedding(len(action_options), F)
                for action_name, action_options in ACTION_CONFIG.items()
            }
        )

    def forward(self, obs, outputs_b=None):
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

        # autoregressive actions
        B = feature.size(0)
        mask = obs[const.mask]
        for action_name in ACTION_CONFIG:
            # decode
            action_logits = self.action_heads[action_name](feature)

            # mask
            action_mask = mask.flatten(2).any(-1).float() if len(mask.size()) > 2 else mask
            action_logits = action_logits - (1 - action_mask) * 1e12
            outputs[action_name] = {const.logits: action_logits}

            # sample
            action_dist = Categorical(logits=action_logits)
            action = outputs_b[action_name][const.action] if outputs_b else action_dist.sample()
            outputs[action_name].update({const.action: action})

            # update
            feature = feature + self.action_embeddings[action_name](action)
            mask = mask[range(B), action]

        return outputs
