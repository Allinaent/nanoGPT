import os
import torch
from contextlib import nullcontext


def get_device(device_str='cuda'):
    if 'cuda' in device_str and torch.cuda.is_available():
        return device_str
    if device_str == 'mps' and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def get_device_type(device):
    return 'cuda' if 'cuda' in device else 'mps' if device == 'mps' else 'cpu'


def get_dtype(dtype_str='bfloat16'):
    if dtype_str == 'bfloat16' and not torch.cuda.is_bf16_supported():
        dtype_str = 'float16'
    return {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype_str]


def setup_device_and_dtype(device_str='cuda', dtype_str='bfloat16'):
    device = get_device(device_str)
    device_type = get_device_type(device)
    ptdtype = get_dtype(dtype_str)
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    return device, device_type, ptdtype, ctx


def set_seed(seed=1337):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
