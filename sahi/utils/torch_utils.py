import re
from os import environ
from typing import Any, Optional, Union

import numpy as np
import torch
from PIL.Image import Image


def empty_cuda_cache() -> None:
    torch.cuda.empty_cache()


def to_float_tensor(img: Union[np.ndarray, Image]) -> "torch.Tensor":
    """
    Converts a PIL.Image (RGB) or numpy.ndarray (H x W x C) in the range
    [0, 255] to a torch.FloatTensor of shape (C x H x W).
    Args:
        img: PIL.Image or numpy array
    Returns:
        torch.tensor
    """
    nparray: np.ndarray
    if isinstance(img, np.ndarray):
        nparray = img
    else:
        nparray = np.array(img)
    nparray = nparray.transpose((2, 0, 1))
    tensor = torch.from_numpy(np.array(nparray)).float()
    if tensor.max() > 1:
        tensor /= 255
    return tensor


def torch_to_numpy(img: Any) -> np.ndarray:
    img = img.numpy()
    if img.max() > 1:
        img /= 255
    return img.transpose((1, 2, 0))


def select_device(device: Optional[str] = None) -> "torch.device":
    """
    NO
    """

    arg = "mps"

    return torch.device(arg)
