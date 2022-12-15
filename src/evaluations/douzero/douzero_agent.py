import numpy as np
import torch

from configs import OnlineConfig
from evaluations.douzero.models import model_dict, model_dict_resnet
from evaluations.douzero.preprocess import get_obs
from evaluations.local_agent import LocalAgent


def _load_model(position, model_path, model_type):
    if model_type == "resnet":
        model = model_dict_resnet[position]()
    else:
        model = model_dict[position]()
    model_state_dict = model.state_dict()
    if torch.cuda.is_available() and False:
        pretrained = torch.load(model_path.format(position), map_location="cuda:0")
    else:
        pretrained = torch.load(model_path.format(position), map_location="cpu")
    pretrained = {k: v for k, v in pretrained.items() if k in model_state_dict}
    model_state_dict.update(pretrained)
    model.load_state_dict(model_state_dict)
    if torch.cuda.is_available() and False:
        model.cuda()
    model.eval()
    return model


class DouZeroAgent:
    def __init__(self, model_path):
        self.name = "DouZero"
        self.model_type = "resnet" if "resnet" in model_path else "mlp"

        config = OnlineConfig().config["config"]
        self.bid_agent = LocalAgent(config["adp_model_path"])

        self.model_dict = {}
        for pos in ["landlord", "landlord_up", "landlord_down"]:
            self.model_dict[pos] = _load_model(pos, model_path, self.model_type)

    def act(self, infoset):
        if infoset.is_bid_phase:
            return self.bid_agent.act(infoset)

        if len(infoset.legal_actions) == 1:
            return infoset.legal_actions[0], 0

        if self.model_type == "resnet":
            # Magic resnet value.
            infoset.bid_info = np.array([
                [1, 0.5, 1],
                [1, 1, 1],
                [1, 1, -4],
                [1, 1, 1]])
            infoset.multiply_info = [1, 1, 1]

        pos = infoset.player_position
        obs = get_obs(infoset, self.model_type)

        z_batch = torch.from_numpy(obs["z_batch"]).float()
        x_batch = torch.from_numpy(obs["x_batch"]).float()
        if torch.cuda.is_available() and False:
            z_batch, x_batch = z_batch.cuda(), x_batch.cuda()
        y_pred = self.model_dict[pos].forward(z_batch, x_batch, return_value=True)["values"]
        y_pred = y_pred.detach().cpu().numpy()
        if self.model_type == "resnet":
            y_pred = y_pred * 8

        best_action_index = np.argmax(y_pred, axis=0)[0]
        best_action = infoset.legal_actions[best_action_index]

        return best_action, 0
