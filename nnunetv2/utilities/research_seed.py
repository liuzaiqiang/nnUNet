"""Optional research seed control, preserving native algorithm and split seed."""
import os
import random
import re


def parse_seed(value):
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,9}", value):
        raise ValueError("SEED must be a canonical nonnegative integer")
    seed = int(value)
    if seed > 2**32 - 1:
        raise ValueError("SEED must be <= 4294967295 (NumPy seed range)")
    return seed


def apply_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["NNUNET_RESEARCH_SEED"] = str(seed)
    print(f"RESEARCH_SEED={seed} (Python, NumPy, PyTorch; native non-deterministic augmentation retained)", flush=True)


def augmentation_seeds(count, validation=False):
    """Distinct reproducible NumPy seed lists for the original augmentation workers."""
    raw = os.environ.get("NNUNET_RESEARCH_SEED", "")
    if not raw:
        return None
    import numpy as np
    seed = parse_seed(raw)
    sequence = np.random.SeedSequence([seed, int(validation), 0x4E4E])
    return [int(x) for x in sequence.generate_state(count, dtype=np.uint32)]
