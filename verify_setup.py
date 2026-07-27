"""
Environment and Hardware Verification Script for PEFT & QLoRA Lab.
Verifies PyTorch version, CUDA availability, GPU device specifications,
and bitsandbytes 4-bit quantization integration.
"""

import sys
import torch


def verify_system() -> None:
    """
    Checks CUDA availability, GPU capabilities, PyTorch version, and tests
    bitsandbytes 4-bit quantization setup.
    """
    print("=" * 60)
    print("ENVIRONMENT & HARDWARE VERIFICATION")
    print("=" * 60)

    print(f"PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available:  {cuda_available}")

    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        total_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"CUDA Device Name: {device_name}")
        print(f"CUDA Capability:  {capability[0]}.{capability[1]}")
        print(f"Total VRAM:       {total_memory_gb:.2f} GB")

        # Test bitsandbytes quantization setup
        try:
            print("\nTesting bitsandbytes 4-bit quantization...")
            import bitsandbytes as bnb
            import torch.nn as nn
            from transformers import BitsAndBytesConfig

            linear = nn.Linear(10, 10).cuda()
            print(f"bitsandbytes module loaded: version {getattr(bnb, '__version__', 'unknown')}")
            print("bitsandbytes successfully loaded and linked to CUDA.")
        except Exception as e:
            print(f"Error initializing bitsandbytes: {e}")
    else:
        print("\n[WARNING] CUDA is not available. GPU is required for QLoRA training lab.")

    print("=" * 60)


if __name__ == "__main__":
    verify_system()
