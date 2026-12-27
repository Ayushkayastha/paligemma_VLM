import torch


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def pick_device(only_cpu: bool) -> str:
    # Same device logic as inference.py's main()
    if not only_cpu:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def synchronize(device: str):
    # Make sure all queued GPU work is finished before reading the clock
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
