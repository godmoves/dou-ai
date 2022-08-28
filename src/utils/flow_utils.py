import os
import sys
import time

# NOTE: import flow only here
try:
    import flow.api as flow
except ImportError:
    import utils.mock_api.flow as flow


##################################### summary helper #####################################
# NOTE: careful ! may lead to memory leak.
summary_dict = {}


def merge_scalar(name2value, **kwargs):
    assert len(summary_dict) < 1000
    kwargs = {"dump_window": True} if not kwargs else kwargs
    for name, value in name2value.items():
        key = (name, str(kwargs))
        if key not in summary_dict:
            summary_dict[key] = flow.summary.get_global_scalar(name, **kwargs)
        summary_dict[key].merge(value)
    return name2value


def merge_adder(name2count, **kwargs):
    assert len(summary_dict) < 1000
    kwargs = {"dump_window": True} if not kwargs else kwargs
    for name, value in name2count.items():
        key = (name, str(kwargs))
        if key not in summary_dict:
            summary_dict[key] = flow.summary.get_global_adder(name, **kwargs)
        summary_dict[key].merge(value)
    return name2count


def scalar(name2value):
    # worker record
    for k, v in name2value.items():
        flow.summary.scalar(k, v)
    return name2value


##################################### decorator #####################################
def timer(fn):
    def _fn(*args, **kwargs):
        start = time.time()
        result = fn(*args, **kwargs)
        fn_name = f"{fn.__module__}_{fn.__name__}".replace(".", "_")
        merge_scalar({f"TIMER/{fn_name}": time.time() - start})
        return result

    _fn.__name__ = fn.__name__
    _fn.__module__ = fn.__module__
    return _fn


def counter(fn):
    def _fn(*args, **kwargs):
        result = fn(*args, **kwargs)
        fn_name = f"{fn.__module__}_{fn.__name__}".replace(".", "_")
        merge_adder({f"COUNTER/{fn_name}": 1})
        return result

    _fn.__name__ = fn.__name__
    _fn.__module__ = fn.__module__
    return _fn


##################################### log_dir #####################################
def _get_log_dir():
    prefix = "--log_dir="
    log_dirs = [arg[len(prefix) :] for arg in sys.argv if arg.startswith(prefix)]
    if log_dirs:
        # return log_dir when training
        return log_dirs[0]
    else:
        # return cur_dir otherwise
        return os.path.abspath(".")


log_dir = _get_log_dir()


if __name__ == "__main__":
    print(log_dir)
