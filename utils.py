"""
Shared utilities for nanoGPT.
This module contains common code used across train.py, sample.py, and bench.py.
"""

import os
import pickle
from contextlib import nullcontext

import numpy as np
import torch


def setup_device(device, dtype):
    """
    Set up device and autocast context.
    
    Args:
        device (str): Target device ('cpu', 'cuda', 'cuda:0', etc.)
        dtype (str): Data type ('float32', 'bfloat16', 'float16')
        
    Returns:
        tuple: (device_type, ptdtype, ctx)
            - device_type: 'cuda' or 'cpu'
            - ptdtype: torch dtype
            - ctx: autocast context or nullcontext for cpu
    """
    # Set up device type
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    
    # Convert string dtype to torch dtype
    ptdtype = {
        'float32': torch.float32,
        'bfloat16': torch.bfloat16,
        'float16': torch.float16
    }[dtype]
    
    # Set up autocast context
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(
        device_type=device_type, dtype=ptdtype
    )
    
    return device_type, ptdtype, ctx


def set_seed(seed, device_type='cuda'):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed (int): Random seed
        device_type (str): Device type ('cuda' or 'cpu')
    """
    torch.manual_seed(seed)
    if device_type == 'cuda':
        torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def get_meta_info(data_dir):
    """
    Get vocabulary information from meta.pkl file if it exists.
    
    Args:
        data_dir (str): Directory containing meta.pkl
        
    Returns:
        tuple: (meta_vocab_size, meta)
            - meta_vocab_size: Vocabulary size from meta file
            - meta: Full meta dictionary
    """
    meta_path = os.path.join(data_dir, 'meta.pkl')
    meta_vocab_size = None
    meta = None
    
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta['vocab_size']
        print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")
    
    return meta_vocab_size, meta


def get_encoder_decoder(meta):
    """
    Get encoder and decoder functions from meta information.
    
    Args:
        meta (dict): Meta dictionary containing stoi and itos
        
    Returns:
        tuple: (encode, decode)
            - encode: Function to encode string to token list
            - decode: Function to decode token list to string
    """
    if meta and 'stoi' in meta and 'itos' in meta:
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
        return encode, decode
    else:
        # Fall back to tiktoken for GPT-2 encodings
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
        return encode, decode


class TextDataset(torch.utils.data.IterableDataset):
    """
    IterableDataset for loading text data from memmap files.
    Avoids memory leaks by properly handling the memmap and supports
    efficient iteration with PyTorch's DataLoader.
    
    Args:
        data_dir (str): Directory containing the data files
        split (str): 'train' or 'val'
        block_size (int): Size of each sequence block
        batch_size (int): Batch size (for worker information)
        infinite (bool): If True, iterate infinitely over the data
    """
    
    def __init__(self, data_dir, split, block_size, batch_size=1, infinite=True):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.block_size = block_size
        self.batch_size = batch_size
        self.infinite = infinite
        
        # Load the memmap once during initialization
        self.data_path = os.path.join(data_dir, f'{split}.bin')
        self._load_data()
        
    def _load_data(self):
        """Load the memmap file."""
        self.data = np.memmap(self.data_path, dtype=np.uint16, mode='r')
        self.data_len = len(self.data)
        
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is None:
            # Single-process data loading
            start_idx = 0
            end_idx = self.data_len - self.block_size
        else:
            # Multi-process data loading: split workload across workers
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
            
            # Calculate indices for this worker
            per_worker = (self.data_len - self.block_size + num_workers - 1) // num_workers
            start_idx = worker_id * per_worker
            end_idx = min(start_idx + per_worker, self.data_len - self.block_size)
        
        # Generator loop
        while True:
            # Generate random indices within this worker's range
            idx = np.random.randint(start_idx, end_idx)
            
            # Get x and y sequences
            x = torch.from_numpy((self.data[idx:idx+self.block_size]).astype(np.int64))
            y = torch.from_numpy((self.data[idx+1:idx+1+self.block_size]).astype(np.int64))
            
            yield x, y
            
            if not self.infinite:
                break


def create_dataloader(data_dir, split, block_size, batch_size, 
                      device_type='cuda', num_workers=0, pin_memory=True):
    """
    Create a DataLoader for text data.
    
    Args:
        data_dir (str): Directory containing the data files
        split (str): 'train' or 'val'
        block_size (int): Size of each sequence block
        batch_size (int): Batch size
        device_type (str): Device type for pin_memory optimization
        num_workers (int): Number of worker processes
        pin_memory (bool): Whether to pin memory for faster GPU transfer
        
    Returns:
        DataLoader: PyTorch DataLoader instance
    """
    dataset = TextDataset(data_dir, split, block_size, batch_size)
    
    # Pin memory only if using CUDA
    pin_memory = pin_memory and (device_type == 'cuda')
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # IterableDataset doesn't support shuffling (handled internally)
        shuffle=False
    )
    
    return dataloader


def get_batch_from_dataloader(dataloader_iter, device, non_blocking=True):
    """
    Get a batch from the dataloader iterator and move to device.
    
    Args:
        dataloader_iter: Iterator from DataLoader
        device (str): Target device
        non_blocking (bool): Whether to use non-blocking transfer
        
    Returns:
        tuple: (x, y) batch tensors on device
    """
    x, y = next(dataloader_iter)
    x = x.to(device, non_blocking=non_blocking)
    y = y.to(device, non_blocking=non_blocking)
    return x, y