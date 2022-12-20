import os
import torch
import onnxruntime
from onnx import load_model, save_model
from onnxmltools.utils import float16_converter

from configs import OnlineConfig
from main.flow_model import FlowModel
from ai.onnx_network import Network
from utils.math_utils import deep_numpy

class ONNXModel(FlowModel):
    def __init__(self):
        super().__init__()
        self.network = Network()
    
    def export_onnx(self, export_onnx_path, obs):
        torch.onnx.export(
            self.network,
            {"obs": obs},
            export_onnx_path,
            export_params=True,
            opset_version=16,
            do_constant_folding=True,
            input_names=list(obs.keys())
        )

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.ort_session = onnxruntime.InferenceSession(export_onnx_path)

    def set_weights(self, weights):
        super().set_weights(weights)
    
    def load_weights(self, model_path, export_onnx_name, obs):
        super().load_weights(*model_path)
        self.export_onnx(export_onnx_name, obs)

    def predict(self, observations_numpy, observations_torch):
        result = self.ort_session.run(None, observations_numpy)
        outputs = {}
        outputs["value"] = result[0]
        outputs["bid_logits"] = result[1]
        outputs["bid_action"] = result[2]
        outputs["num_logits"] = result[3]
        outputs["num_action"] = result[4]
        outputs["card_logits"] = result[5]
        outputs["card_action"] = result[6]
        real_output = self.network(observations_torch)
        return outputs


def export_onnx_model():
    config = OnlineConfig().config["config"]
    export_onnx_data = torch.load("/cephfs/HZ-AI/usr/hezhiqiang/dou-ai/obs.pkl", map_location=torch.device('cpu'))
    onnx_model = ONNXModel()
    onnx_model.load_weights(
        model_path=(os.path.split(config['adp_lv7_model_path'])),
        export_onnx_name='adp_lv7_model_path.onnx',
        obs=export_onnx_data
    )
    
    input_obs_numpy = deep_numpy(export_onnx_data)
    output = onnx_model.predict(
        observations_numpy=input_obs_numpy,
        observations_torch=export_onnx_data
    )
    print("output:", output)


def convert_model():
    float32_model_path = "adp_cut_model.onnx"
    float32_model_filename = os.path.split(float32_model_path)[-1]
    float32_model_rootpath = os.path.split(float32_model_path)[0]
    float16_model_path = os.path.join(float32_model_rootpath, "float16_" + float32_model_filename)
    onnx_model = load_model(float32_model_path)
    trans_model = float16_converter.convert_float_to_float16(onnx_model,keep_io_types=True)
    save_model(trans_model, float16_model_path)


if __name__ == "__main__":
    # export_onnx_model()
    convert_model()
    
