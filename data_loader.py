import os
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader


class GPTDataset(IterableDataset):
    def __init__(self, data_dir, split, block_size, seed=1337):
        self.data_dir = data_dir
        self.split = split
        self.block_size = block_size
        self.seed = seed
        
        filename = 'train.bin' if split == 'train' else 'val.bin'
        self.data_path = os.path.join(data_dir, filename)
        
        self.data = None
        self.length = 0
        
    def __len__(self):
        if self.data is None:
            self.data = np.memmap(self.data_path, dtype=np.uint16, mode='r')
            self.length = len(self.data)
        return self.length
    
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_seed = self.seed
        else:
            worker_seed = self.seed + worker_info.id
        
        if self.data is None:
            self.data = np.memmap(self.data_path, dtype=np.uint16, mode='r')
            self.length = len(self.data)
        
        np.random.seed(worker_seed)
        
        while True:
            idx = np.random.randint(0, self.length - self.block_size)
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y


def create_data_loader(data_dir, split, batch_size, block_size, device, num_workers=0, seed=1337):
    dataset = GPTDataset(data_dir, split, block_size, seed)
    
    def collate_fn(batch):
        x_list, y_list = zip(*batch)
        x = torch.stack(x_list)
        y = torch.stack(y_list)
        
        device_type = 'cuda' if 'cuda' in device else 'cpu'
        if device_type == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        
        return x, y
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device_type == 'cuda'),
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0
    )
    
    return dataloader


def get_batch(data_dir, split, batch_size, block_size, device):
    data_path = os.path.join(data_dir, 'train.bin' if split == 'train' else 'val.bin')
    data = np.memmap(data_path, dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    
    return x, y
