import os
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader


def get_device_info(device='cuda'):
    """
    获取设备信息和自动混合精度上下文。

    Args:
        device: 设备类型，如 'cuda', 'cpu', 'cuda:0' 等

    Returns:
        tuple: (device, device_type, ptdtype, ctx)
            - device: 设备字符串
            - device_type: 'cuda' 或 'cpu'
            - ptdtype: PyTorch数据类型
            - ctx: 自动混合精度上下文或nullcontext
    """
    device_type = 'cuda' if 'cuda' in device else 'cpu'

    # 自动检测最佳dtype
    if device_type == 'cuda':
        dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
    else:
        dtype = 'float32'

    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    return device, device_type, ptdtype, ctx, dtype


def setup_torch_backends():
    """设置PyTorch后端优化选项。"""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def setup_ddp(device, backend='nccl'):
    """
    设置分布式数据并行(DDP)环境。

    Args:
        device: 当前设备
        backend: 分布式后端

    Returns:
        tuple: (ddp, ddp_rank, ddp_local_rank, ddp_world_size, master_process, seed_offset, device)
    """
    ddp = int(os.environ.get('RANK', -1)) != -1

    if ddp:
        from torch.distributed import init_process_group
        init_process_group(backend=backend)
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
        seed_offset = ddp_rank
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        seed_offset = 0

    return ddp, ddp_rank, ddp_local_rank, ddp_world_size, master_process, seed_offset, device


class GPTDataset(IterableDataset):
    """
    用于GPT训练的自定义IterableDataset。
    使用内存映射文件高效加载大数据集，支持批量预取。
    """

    def __init__(self, data_dir, split='train', block_size=1024, batch_size=12, device='cuda', device_type='cuda'):
        """
        Args:
            data_dir: 数据目录路径
            split: 'train' 或 'val'
            block_size: 序列长度
            batch_size: 批次大小
            device: 目标设备
            device_type: 设备类型 ('cuda' 或 'cpu')
        """
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.device_type = device_type

        # 加载内存映射文件
        data_path = os.path.join(data_dir, f'{split}.bin')
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.data_len = len(self.data)

    def __iter__(self):
        """生成无限数据流。"""
        while True:
            # 随机选择起始位置
            ix = torch.randint(self.data_len - self.block_size, (self.batch_size,))

            # 构建输入和目标序列
            x = torch.stack([torch.from_numpy((self.data[i:i+self.block_size]).astype(np.int64)) for i in ix])
            y = torch.stack([torch.from_numpy((self.data[i+1:i+1+self.block_size]).astype(np.int64)) for i in ix])

            # 移动到设备
            if self.device_type == 'cuda':
                x = x.pin_memory().to(self.device, non_blocking=True)
                y = y.pin_memory().to(self.device, non_blocking=True)
            else:
                x = x.to(self.device)
                y = y.to(self.device)

            yield x, y

    def __len__(self):
        """返回数据集长度（用于参考）。"""
        return self.data_len // self.block_size


def create_dataloader(data_dir, split='train', block_size=1024, batch_size=12,
                      device='cuda', device_type='cuda', num_workers=0):
    """
    创建DataLoader用于GPT训练。

    Args:
        data_dir: 数据目录路径
        split: 'train' 或 'val'
        block_size: 序列长度
        batch_size: 批次大小
        device: 目标设备
        device_type: 设备类型
        num_workers: 数据加载的工作进程数（建议保持0以避免内存映射问题）

    Returns:
        DataLoader: PyTorch DataLoader实例
    """
    dataset = GPTDataset(data_dir, split, block_size, batch_size, device, device_type)

    # 使用DataLoader，num_workers=0以避免内存映射的并发问题
    dataloader = DataLoader(
        dataset,
        batch_size=None,  # 数据集已经返回完整批次
        num_workers=num_workers,
        pin_memory=False  # 我们已经在数据集中手动处理了pin_memory
    )

    return dataloader


def get_batch_simple(data_dir, split, block_size, batch_size, device, device_type):
    """
    简单的get_batch函数，保持与原始实现兼容。
    每次调用重新创建np.memmap以避免内存泄漏。

    Args:
        data_dir: 数据目录
        split: 'train' 或 'val'
        block_size: 序列长度
        batch_size: 批次大小
        device: 目标设备
        device_type: 设备类型 ('cuda' 或 'cpu')

    Returns:
        tuple: (x, y) 输入和目标张量
    """
    data_path = os.path.join(data_dir, f'{split}.bin')
    data = np.memmap(data_path, dtype=np.uint16, mode='r')

    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])

    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)

    return x, y
