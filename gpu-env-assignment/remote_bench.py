"""課程 GPU 伺服器（Tesla T4）環境驗證與 benchmark。

與 Colab / 本機使用完全相同的 matmul benchmark，確保三個環境的數字可直接比較。
用法（伺服器上）：python3 remote_bench.py
"""
import platform
import subprocess
import sys
import time

import torch

print("=== C. Course GPU server (remote via SSH) ===")
print("timestamp:", time.strftime("%Y-%m-%d %H:%M:%S"))
print("hostname :", platform.node())
print("platform :", platform.platform())
print("python   :", sys.version.split()[0])
print("torch    :", torch.__version__)
print("cuda ok  :", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"  gpu[{i}] :", torch.cuda.get_device_name(i))
print("capability:", torch.cuda.get_device_capability(0))
print("arch list:", torch.cuda.get_arch_list())
print()

n, iters = 4096, 50
for name, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
    a = torch.randn(n, n, device="cuda", dtype=dt)
    b = torch.randn(n, n, device="cuda", dtype=dt)
    c = a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    c = [a @ b for _ in range(iters)][-1]
    torch.cuda.synchronize()
    sec = time.time() - t0
    print(f"{name}: {iters} x {n}^2 matmul in {sec:.3f}s -> {2 * n**3 * iters / sec / 1e12:.2f} TFLOPS")

print("VRAM total: %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1024**3))
print()
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
