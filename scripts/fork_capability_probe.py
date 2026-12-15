"""Can the FLA kernel load on the fork (no torch.distributed), and is the `_scaled_mm` patch live?

Two independent yes/no questions, neither needs the 19 GB checkpoint:

  1. device_mesh shim -> does `kernels.get_kernel('kernels-community/fla')` import on a build
     whose torch.distributed.is_available() is False?
  2. row-major mat2 in `_scaled_mm` -> is patch 0001 compiled into this build?
     (single-copy fp8 is impossible without it)

  /home/brosnan/torch-fp8/pytorch/.venv/bin/python scripts/fork_capability_probe.py
"""
from __future__ import annotations

import traceback

import torch


def q1_device_mesh_shim():
    import torch.distributed as dist
    print(f"[q1] torch {torch.__version__} | distributed.is_available()={dist.is_available()} "
          f"| DeviceMesh exported={hasattr(dist, 'DeviceMesh')}")
    if hasattr(dist, "DeviceMesh"):
        print("[q1] already exported")
    else:
        try:
            from torch.distributed.device_mesh import DeviceMesh
            dist.DeviceMesh = DeviceMesh
            print(f"[q1] injected DeviceMesh from torch.distributed.device_mesh -> {DeviceMesh}")
        except Exception:
            print("[q1] device_mesh import FAILED:")
            traceback.print_exc(limit=2)
            return False
    from kernels import get_kernel
    latest = None
    try:
        from kernels import get_local_kernel_versions  # noqa: F401
    except Exception:                                                        # noqa: BLE001
        pass
    for ver in (None, 3, 2):
        try:
            k = get_kernel("kernels-community/fla") if ver is None else \
                get_kernel("kernels-community/fla", version=ver)
            print(f"[q1] fla kernel imported (version={ver}): {k}")
            return True
        except Exception as exc:                                             # noqa: BLE001
            latest = exc
            print(f"[q1] fla version={ver} FAILED: {type(exc).__name__}: {str(exc)[:200]}")
    return False


def q2_scaled_mm_rowmajor():
    """_scaled_mm(x (M,K), W (K,N)) with W supplied as a row-major (K,N) view = W.t() of (N,K)."""
    dev = "cuda:0"
    M, K, N = 256, 512, 128
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) / K ** 0.5     # (N,K) the real layout
    ref = x @ w.t()
    x8 = x.to(torch.float8_e4m3fn)
    w8 = w.to(torch.float8_e4m3fn)
    sa = torch.tensor(1.0, device=dev)
    sb = torch.tensor(1.0, device=dev)
    w_rowmajor_kn = w8.t().contiguous()      # (K,N) contiguous == what dgrad wants unpatched
    for name, mat2 in (("col-major mat2 (w.t() native view)", w8.t()),
                       ("row-major mat2 (needs patch 0001)", w_rowmajor_kn)):
        try:
            y = torch._scaled_mm(x8, mat2, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            rel = float((y - ref).norm() / ref.norm())
            print(f"[q2] {name}: OK  rel-err {rel:.4f}  shape {tuple(y.shape)}")
        except Exception as exc:                                             # noqa: BLE001
            print(f"[q2] {name}: REJECTED -> {str(exc).splitlines()[0][:160]}")


if __name__ == "__main__":
    ok1 = q1_device_mesh_shim()
    q2_scaled_mm_rowmajor()
    print(f"\nSUMMARY: fla_kernel_loads={ok1}")
