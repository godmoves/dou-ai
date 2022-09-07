import json
import os

from configs import config
from utils import flow_utils


def config_dict(c: type = config):
    if isinstance(c, type):
        return {k: config_dict(v) for k, v in c.__dict__.items() if not k.startswith("__")}
    else:
        return c


def load_config(c_dict: dict, c: type = config):
    if isinstance(c, type):
        for k, v in c_dict.items():
            c_k = getattr(c, k)
            if isinstance(c_k, type):
                load_config(v, getattr(c, k))
            else:
                setattr(c, k, v)


config_file_mtime = 0
config_file = os.path.join(flow_utils.log_dir, "config.json")


def save_config(file=None):
    file = file if file else config_file
    dirname = os.path.dirname(file)
    os.makedirs(dirname) if not os.path.exists(dirname) else None
    c_dict = config_dict()
    with open(file, "w+") as f:
        json.dump(config_dict(), f)
    print(f"save config in {file}: {c_dict}")


@flow_utils.timer
def refresh_config(file=None):
    if config.online:
        return

    global config_file_mtime
    file = file if file else config_file
    file_mtime = os.path.getmtime(file)
    if file_mtime != config_file_mtime:
        config_file_mtime = file_mtime
        with open(file, "r+") as f:
            load_config(json.load(f))
        print(f"load config from {file}: {config_dict()}")


if __name__ == "__main__":
    import time

    save_config()
    while True:
        refresh_config()
        time.sleep(5)
