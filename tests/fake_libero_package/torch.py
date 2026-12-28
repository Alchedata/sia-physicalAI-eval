"""The harness patches ``torch.load`` before it imports LIBERO; nothing here calls it."""


def load(*args, **kwargs):
    raise NotImplementedError
