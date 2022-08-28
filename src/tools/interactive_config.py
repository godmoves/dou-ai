import sys

sys.argv.append("--log_dir=/cephfs/doudizhu/logs/exp.1661937491525808982")

from configs import config
from utils import config_utils


def deep_diff(d1: dict, d2: dict, prefix=""):
    for k, v1 in d1.items():
        v2 = d2[k]
        if isinstance(v1, dict):
            deep_diff(v1, v2, prefix=f"{prefix}/{k}")
        elif v1 != v2:
            print("*" * 10, f"{prefix}: {v1} -> {v2}")


# load current
config_utils.refresh_config()
old_config = config_utils.config_dict()

# modify config
config.algo_config.lr = 1e-4

# print difference
new_config = config_utils.config_dict()
deep_diff(old_config, new_config, "config")

# send new config
flag = input("Save? [Yy/Nn]:")
if flag.upper() == "Y":
    config_utils.save_config()
