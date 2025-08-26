import os 
import torch 
import numpy as np 
from typing import Any
import random

def guarantee_reproducibility(random_seed: int = 125) -> Any:
    """
    Lock seed for reproducibility and reduce training time.

    Considerations:
        Seed:
            - numpy.random.seed()
            - torch.manual_seed()
            - torch.cuda.manual_seed()
            - torch.cuda.manual_seed_all() if multi-GPU
            - torch.backends.cudnn.deterministic = True
            - torch.backends.cudnn.benchmark = False
        Training speed:
            - cuda.allow_tf32 = True
            - cudnn.allow_tf32 = True

    See https://pytorch.org/docs/stable/notes/randomness.html for more information.

    :return: DEVICE
    """
    # GPU Setting
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("----- GPU INFO -----\nDevice:", DEVICE)
    print("Count of using GPUs:", torch.cuda.device_count())
    print("Current cuda device:", torch.cuda.current_device())
    gpu_ids = list(map(str, list(range(torch.cuda.device_count()))))
    total_gpu_memory = 0
    for gpu_id in gpu_ids:
        total_gpu_memory += torch.cuda.get_device_properties(
            "cuda:" + gpu_id
        ).total_memory
    print("Total GPU Memory :", total_gpu_memory, "\n--------------------")

    # Lock seed for reproducibility
    if torch.cuda.is_available():
        os.environ["PYTHONHASHSEED"] = str(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        torch.cuda.allow_tf32 = True  # allowing TensorFloat32 for faster training
        # torch.cuda.manual_seed_all(random_seed)   # if use multi-GPU
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.deterministic = (
            True  # turn on for reproducibility ( if turned on, slow down training )
        )
        torch.backends.cudnn.benchmark = False  # turn on for faster training ( if turned on, may be not reproducible )
        torch.backends.cudnn.allow_tf32 = True  # allowing TensorFloat32 for faster training
    else:
        print("cuda is not available")
    return DEVICE

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
