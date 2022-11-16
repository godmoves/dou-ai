import os

import flow.api as flow
from configs import config
from flow.api import Actor
from flow.api import Cluster
from flow.api import Configure
from flow.api import Framework
from flow.api import Learner
from flow.api import ModelDescriptor
from flow.api import Predictor
from main.flow_env import FlowEnv
from main.flow_model import FlowModel
from utils import const
import time


def train(gpu_ips, cpu_ips):
    datetime = time.strftime("%Y%m%d%H%M%S", time.localtime())

    # initialize flow
    log_dir = f"{config.exp_config.base_log_dir}." + datetime

    configure = flow.initialize(Configure(log_dir=log_dir, framework=Framework.PyTorch, is_fixed_log_dir=True,
                                          minloglevel=1))
    print(f"#### experiment path: {configure.log_dir}")

    # cluster
    cluster = Cluster(
        master_ip=gpu_ips[0],
        worker_ips=gpu_ips + cpu_ips,
    )

    learner = Learner(
        cluster=cluster,
        cpus_per_worker=4,
        placement={ip: config.exp_config.learner_per_gpu_ip for ip in gpu_ips},
    )
    predictor = Predictor(
        cluster=cluster,
        cpus_per_gpu_worker=8,
        gpu_placement={ip: config.exp_config.predictor_per_gpu_ip for ip in gpu_ips},
        cpu_placement={gpu_ips[0]: 8},
    )
    actor = Actor(
        cluster=cluster,
        placement={
            **{ip: config.exp_config.actors_per_gpu_ip for ip in gpu_ips},
            **{ip: config.exp_config.actors_per_cpu_ip for ip in cpu_ips},
        },
    )
    replay_buffer = learner.new_replay_buffer(sample_mode="LIFO")

    # only train one model currently
    model = FlowModel()

    # load weights if needed
    if config.exp_config.load_model:
        model.load_weights(*config.exp_config.load_model)

    # register to predictor
    predict_service_id = predictor.add_predict_service(
        model=model,
        warm_up_obs=None,
        prefetch_batch_to_gpu=True,
        # gpu_batch_size=Config.predict_gpu_batch_size,
        # cpu_batch_size=Config.predict_cpu_batch_size,
        # disable_gpu_batch_size_tuning=True,
        # disable_cpu_batch_size_tuning=True
    )
    # register to learner
    learner.add_weight_subscriber(predictor, predict_service_id)

    # NOTE: the mode description is the BRIDGE between learner, predictor and actor
    model_names_to_descriptors = {
        const.model: ModelDescriptor(
            predictor=predictor,
            predict_service_id=predict_service_id,
            replay_size=config.exp_config.replay_size,
            replay_buffer=replay_buffer,
            fragment_size=1,
        )
    }

    # start generating samples
    actor.start_generate_replays(
        envs_per_worker=config.exp_config.envs_per_actor,
        environment_creator=FlowEnv,
        model_names_to_descriptors=model_names_to_descriptors,
    )

    # enable sampling
    replay_buffer.start_sample(batch_size=config.exp_config.replay_per_batch)

    # start fetching samples
    flow_ckpt_path = os.path.join(log_dir, "appo_checkpoint")
    print(f"#### flow_ckpt_path: {flow_ckpt_path}")
    learner.start_learn(
        model=model,
        prefetch_batch_to_gpu=True,
        checkpoint_dir=flow_ckpt_path,
        checkpoint_weight_version_interval=1000,
        max_data_reuse=config.exp_config.max_data_reuse,
    )

    from utils import config_utils

    print("#" * 60)
    config_utils.save_config(os.path.join(log_dir, "config.json"))
    print("#" * 60)

    print("#### experiment started, run_until_asked_to_quit!")
    cluster.run_until_asked_to_quit()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpus",
        type=str,
        required=False,
        default="127.0.0.1",
        help="gpu nodes ip",
    )
    parser.add_argument(
        "--cpus",
        type=str,
        required=False,
        default="",
        help="cpu nodes ip",
    )
    args = parser.parse_args()

    gpu_ips = args.gpus.split(",")
    cpu_ips = args.cpus.split(",") if args.cpus else []
    print("#### flow location:", flow.__file__)
    print("#### python path:", os.environ.get("PYTHONPATH"))
    print("#### gpu_ips:", gpu_ips)
    print("#### cpu_ips:", cpu_ips)
    assert len(set(gpu_ips + cpu_ips)) == len(gpu_ips) + len(cpu_ips)

    # disable GPU for master to avoid memory problem
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    train(gpu_ips, cpu_ips)


if __name__ == "__main__":
    main()
