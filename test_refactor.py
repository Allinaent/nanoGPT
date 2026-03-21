"""
测试重构后的代码功能
"""
import os
import sys
import tempfile
import numpy as np
import torch

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import GPT, GPTConfig
from utils import (
    get_device_info,
    setup_torch_backends,
    get_batch_simple,
    GPTDataset,
    create_dataloader
)


def test_get_device_info():
    """测试设备信息获取功能"""
    print("\n=== Testing get_device_info ===")

    # 测试 CPU 设备
    device, device_type, ptdtype, ctx, dtype = get_device_info('cpu')
    assert device == 'cpu', f"Expected device='cpu', got '{device}'"
    assert device_type == 'cpu', f"Expected device_type='cpu', got '{device_type}'"
    assert dtype == 'float32', f"Expected dtype='float32' for CPU, got '{dtype}'"
    print(f"  CPU: device={device}, dtype={dtype} ✓")

    # 测试 CUDA 设备（如果可用）
    if torch.cuda.is_available():
        device, device_type, ptdtype, ctx, dtype = get_device_info('cuda')
        assert device == 'cuda', f"Expected device='cuda', got '{device}'"
        assert device_type == 'cuda', f"Expected device_type='cuda', got '{device_type}'"
        assert dtype in ['float16', 'bfloat16'], f"Expected dtype='float16' or 'bfloat16' for CUDA, got '{dtype}'"
        print(f"  CUDA: device={device}, dtype={dtype} ✓")
    else:
        print("  CUDA not available, skipping CUDA test")

    print("  get_device_info tests passed!")


def test_setup_torch_backends():
    """测试 PyTorch 后端设置"""
    print("\n=== Testing setup_torch_backends ===")

    # 这个函数不应该抛出异常
    try:
        setup_torch_backends()
        print("  setup_torch_backends executed without error ✓")
    except Exception as e:
        print(f"  ERROR: setup_torch_backends failed: {e}")
        raise

    print("  setup_torch_backends tests passed!")


def test_model_load_checkpoint():
    """测试模型加载检查点功能"""
    print("\n=== Testing model.load_checkpoint ===")

    # 创建一个小模型
    config = GPTConfig(
        block_size=64,
        vocab_size=100,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        bias=False
    )
    model = GPT(config)

    # 创建临时检查点文件
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        ckpt_path = f.name

    try:
        # 保存检查点
        checkpoint_data = {
            'model': model.state_dict(),
            'model_args': {
                'block_size': 64,
                'vocab_size': 100,
                'n_layer': 2,
                'n_head': 2,
                'n_embd': 64,
                'dropout': 0.0,
                'bias': False
            },
            'iter_num': 100,
            'best_val_loss': 3.5
        }
        torch.save(checkpoint_data, ckpt_path)
        print(f"  Saved checkpoint to {ckpt_path} ✓")

        # 测试从路径加载
        model2 = GPT(config)
        loaded_ckpt = model2.load_checkpoint(ckpt_path, device='cpu')
        assert loaded_ckpt['iter_num'] == 100, f"Expected iter_num=100, got {loaded_ckpt['iter_num']}"
        assert loaded_ckpt['best_val_loss'] == 3.5, f"Expected best_val_loss=3.5, got {loaded_ckpt['best_val_loss']}"
        print("  Load from path test passed ✓")

        # 测试从已加载的字典加载
        model3 = GPT(config)
        loaded_ckpt2 = model3.load_checkpoint(loaded_ckpt, device='cpu')
        assert loaded_ckpt2['iter_num'] == 100, f"Expected iter_num=100, got {loaded_ckpt2['iter_num']}"
        print("  Load from dict test passed ✓")

        # 测试 unwanted_prefix 处理
        # 创建一个带有 _orig_mod. 前缀的检查点
        state_dict_with_prefix = {}
        for k, v in model.state_dict().items():
            state_dict_with_prefix[f'_orig_mod.{k}'] = v

        checkpoint_with_prefix = {
            'model': state_dict_with_prefix,
            'model_args': checkpoint_data['model_args'],
            'iter_num': 200
        }

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f2:
            ckpt_path2 = f2.name
        torch.save(checkpoint_with_prefix, ckpt_path2)

        model4 = GPT(config)
        loaded_ckpt3 = model4.load_checkpoint(ckpt_path2, device='cpu')
        assert loaded_ckpt3['iter_num'] == 200, f"Expected iter_num=200, got {loaded_ckpt3['iter_num']}"
        print("  unwanted_prefix handling test passed ✓")

        os.unlink(ckpt_path2)

    finally:
        if os.path.exists(ckpt_path):
            os.unlink(ckpt_path)

    print("  model.load_checkpoint tests passed!")


def test_get_batch_simple():
    """测试 get_batch_simple 函数"""
    print("\n=== Testing get_batch_simple ===")

    # 创建临时数据目录和文件
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建模拟数据
        data = np.random.randint(0, 1000, size=10000, dtype=np.uint16)
        train_path = os.path.join(tmpdir, 'train.bin')
        val_path = os.path.join(tmpdir, 'val.bin')
        data.tofile(train_path)
        data.tofile(val_path)

        # 测试获取批次
        block_size = 32
        batch_size = 4

        x, y = get_batch_simple(tmpdir, 'train', block_size, batch_size, 'cpu', 'cpu')

        assert x.shape == (batch_size, block_size), f"Expected x shape ({batch_size}, {block_size}), got {x.shape}"
        assert y.shape == (batch_size, block_size), f"Expected y shape ({batch_size}, {block_size}), got {y.shape}"
        assert x.dtype == torch.int64, f"Expected x dtype int64, got {x.dtype}"
        assert y.dtype == torch.int64, f"Expected y dtype int64, got {y.dtype}"
        assert x.device.type == 'cpu', f"Expected x device cpu, got {x.device}"

        # 验证 y 是 x 的右移一位
        assert torch.all(x[:, 1:] == y[:, :-1]), "y should be x shifted right by 1"

        print(f"  x shape: {x.shape}, y shape: {y.shape} ✓")
        print("  get_batch_simple tests passed!")


def test_gpt_dataset():
    """测试 GPTDataset"""
    print("\n=== Testing GPTDataset ===")

    # 创建临时数据目录和文件
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建模拟数据
        data = np.random.randint(0, 1000, size=10000, dtype=np.uint16)
        train_path = os.path.join(tmpdir, 'train.bin')
        data.tofile(train_path)

        # 创建数据集
        dataset = GPTDataset(
            data_dir=tmpdir,
            split='train',
            block_size=32,
            batch_size=4,
            device='cpu',
            device_type='cpu'
        )

        # 测试迭代
        iter_count = 0
        for x, y in dataset:
            assert x.shape == (4, 32), f"Expected x shape (4, 32), got {x.shape}"
            assert y.shape == (4, 32), f"Expected y shape (4, 32), got {y.shape}"
            iter_count += 1
            if iter_count >= 3:
                break

        print(f"  Iterated {iter_count} batches successfully ✓")
        print("  GPTDataset tests passed!")


def test_create_dataloader():
    """测试 create_dataloader 函数"""
    print("\n=== Testing create_dataloader ===")

    # 创建临时数据目录和文件
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建模拟数据
        data = np.random.randint(0, 1000, size=10000, dtype=np.uint16)
        train_path = os.path.join(tmpdir, 'train.bin')
        data.tofile(train_path)

        # 创建 DataLoader
        dataloader = create_dataloader(
            data_dir=tmpdir,
            split='train',
            block_size=32,
            batch_size=4,
            device='cpu',
            device_type='cpu',
            num_workers=0
        )

        # 测试迭代
        iter_count = 0
        for x, y in dataloader:
            assert x.shape == (4, 32), f"Expected x shape (4, 32), got {x.shape}"
            assert y.shape == (4, 32), f"Expected y shape (4, 32), got {y.shape}"
            iter_count += 1
            if iter_count >= 3:
                break

        print(f"  Iterated {iter_count} batches successfully ✓")
        print("  create_dataloader tests passed!")


def test_model_forward():
    """测试模型前向传播"""
    print("\n=== Testing model forward pass ===")

    config = GPTConfig(
        block_size=64,
        vocab_size=100,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        bias=False
    )
    model = GPT(config)

    # 测试推理模式
    batch_size = 2
    seq_len = 32
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    logits, loss = model(idx)
    assert logits.shape == (batch_size, 1, config.vocab_size), f"Expected logits shape ({batch_size}, 1, {config.vocab_size}), got {logits.shape}"
    assert loss is None, "Loss should be None in inference mode"
    print(f"  Inference: logits shape {logits.shape} ✓")

    # 测试训练模式
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss = model(idx, targets)
    assert logits.shape == (batch_size, seq_len, config.vocab_size), f"Expected logits shape ({batch_size}, {seq_len}, {config.vocab_size}), got {logits.shape}"
    assert loss is not None, "Loss should not be None in training mode"
    assert loss.dim() == 0, f"Loss should be scalar, got shape {loss.shape}"
    print(f"  Training: logits shape {logits.shape}, loss {loss.item():.4f} ✓")

    print("  Model forward pass tests passed!")


def test_model_generate():
    """测试模型生成函数"""
    print("\n=== Testing model.generate ===")

    config = GPTConfig(
        block_size=64,
        vocab_size=100,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        bias=False
    )
    model = GPT(config)
    model.eval()

    # 测试生成
    batch_size = 1
    start_len = 10
    max_new_tokens = 20

    idx = torch.randint(0, config.vocab_size, (batch_size, start_len))
    generated = model.generate(idx, max_new_tokens, temperature=1.0, top_k=None)

    expected_len = start_len + max_new_tokens
    assert generated.shape == (batch_size, expected_len), f"Expected shape ({batch_size}, {expected_len}), got {generated.shape}"
    print(f"  Generated sequence: {generated.shape} ✓")

    print("  Model generate tests passed!")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Running nanoGPT Refactor Tests")
    print("=" * 60)

    tests = [
        test_get_device_info,
        test_setup_torch_backends,
        test_model_load_checkpoint,
        test_get_batch_simple,
        test_gpt_dataset,
        test_create_dataloader,
        test_model_forward,
        test_model_generate,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n  FAILED: {test.__name__}")
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
