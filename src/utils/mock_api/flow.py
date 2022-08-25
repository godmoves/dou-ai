import builtins


class Model:
    def __setstate__(self, state):
        self._state = state


class Merge:
    def merge(self, k):
        pass


class Summary:
    def scalar(self, k, v, step: int = -1, description: str = ""):
        pass

    def get_global_scalar(self, name: str, dump_origin: bool = False, dump_window: bool = False, step_name: str = ""):
        return Merge()

    def get_global_adder(self, name: str, dump_origin: bool = False, dump_window: bool = False, step_name: str = ""):
        return Merge()

    def get_global_maxer(self, name: str, dump: bool = False, step_name: str = ""):
        return Merge()

    def get_global_miner(self, name: str, dump: bool = False, step_name: str = ""):
        return Merge()

    def get_latency_recorder(self, name: str, window_size: int = 60, dump: bool = True):
        return Merge()


summary = Summary()


def print(string, to_master=False):
    builtins.print(string)
