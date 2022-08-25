class hvd:
    Sum = None

    @staticmethod
    def init():
        pass

    @staticmethod
    def rank():
        return 0

    @staticmethod
    def size():
        return 1

    @staticmethod
    def allreduce(tensor, op):
        return tensor

    @staticmethod
    def DistributedGradientTape(tape):
        return tape

    @staticmethod
    def DistributedOptimizer(optimizer, *args, **kargs):
        return optimizer
