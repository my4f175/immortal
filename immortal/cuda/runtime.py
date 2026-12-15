"""Zero-nvcc NVRTC CUDA C++ compiler and cached PyTorch kernel launcher."""
from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import sys
import sysconfig
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_CSRC_DIR = pathlib.Path(__file__).resolve().parent / "csrc"
_CACHE_DIR = pathlib.Path(__file__).resolve().parents[2] / ".cache"
_EXT = None


def _build_and_load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src = _CSRC_DIR / "launcher.cpp"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    so_path = _CACHE_DIR / f"_immortal_cuda_{src_hash}.so"

    if not so_path.exists():
        import torch.utils.cpp_extension as ce

        inc_dirs = ce.include_paths(cuda=False)
        py_inc = sysconfig.get_path("include")
        if py_inc and py_inc not in inc_dirs:
            inc_dirs.append(py_inc)
        lib_dirs = list(ce.library_paths(cuda=False)) + [str(pathlib.Path(sys.prefix) / "lib")]

        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-D_GLIBCXX_USE_CXX11_ABI=" + ("1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"),
            str(src),
            "-o",
            str(so_path),
        ]
        for inc in inc_dirs:
            cmd.append(f"-I{inc}")
        for libd in lib_dirs:
            cmd.append(f"-L{libd}")
            cmd.append(f"-Wl,-rpath,{libd}")
        cmd.extend(["-ltorch", "-ltorch_cpu", "-ltorch_python", "-lc10", "-ldl"])

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile _immortal_cuda:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )

    import ctypes
    for _nv in (
        str(pathlib.Path(sys.prefix) / "lib" / "libnvrtc.so.12"),
        "libnvrtc.so.12",
        "libnvrtc.so",
    ):
        try:
            ctypes.CDLL(_nv, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass

    import importlib.util

    spec = importlib.util.spec_from_file_location("_immortal_cuda", str(so_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT = mod
    return _EXT


def _get_sm_arch() -> str:
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


class CudaKernel:
    """Thin callable wrapper around a compiled CUfunction."""

    def __init__(self, ext, fn_handle: int, name: str, arg_spec: str, mod=None):
        self._ext = ext
        self._fn = fn_handle
        self._mod = mod
        self.name = name
        self.arg_spec = arg_spec

    def __call__(
        self,
        grid: Tuple[int, int, int] | int,
        block: Tuple[int, int, int] | int,
        *args,
        shared_mem: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        if isinstance(grid, int):
            gx, gy, gz = grid, 1, 1
        else:
            gx, gy, gz = grid
        if isinstance(block, int):
            bx, by, bz = block, 1, 1
        else:
            bx, by, bz = block
        s = torch.cuda.current_stream().cuda_stream if stream is None else stream.cuda_stream
        self._ext.launch(
            self._fn, gx, gy, gz, bx, by, bz, shared_mem, int(s), self.arg_spec, args
        )


class CudaModule:
    """Compiled NVRTC module loaded into the active PyTorch CUDA context."""

    def __init__(
        self,
        source: str,
        name: str = "kernel.cu",
        headers: Optional[Dict[str, str]] = None,
        extra_opts: Optional[Sequence[str]] = None,
    ):
        self._ext = _build_and_load_ext()
        arch = _get_sm_arch()
        opts = [
            f"--gpu-architecture={arch}",
            "--std=c++17",
            "--use_fast_math",
            "-default-device",
        ]
        # Remove -default-device (invalid in NVRTC); keep standard options
        opts = [
            f"--gpu-architecture={arch}",
            "--std=c++17",
            "--use_fast_math",
        ]
        if extra_opts:
            opts.extend(extra_opts)

        hdr_names: List[str] = []
        hdr_srcs: List[str] = []
        if headers:
            for k in sorted(headers.keys()):
                hdr_names.append(k)
                hdr_srcs.append(headers[k])

        h = hashlib.sha256()
        h.update(arch.encode())
        h.update(b"\0")
        h.update("|".join(opts).encode())
        h.update(b"\0")
        h.update(source.encode())
        for k, v in zip(hdr_names, hdr_srcs):
            h.update(b"\0")
            h.update(k.encode())
            h.update(b"\0")
            h.update(v.encode())
        key = h.hexdigest()[:16]

        cubin_dir = _CACHE_DIR / "cubin"
        cubin_dir.mkdir(parents=True, exist_ok=True)
        cubin_path = cubin_dir / f"{pathlib.Path(name).stem}_{arch}_{key}.cubin"

        if cubin_path.exists():
            cubin = cubin_path.read_bytes()
        else:
            cubin = self._ext.compile_cu(source, name, opts, hdr_names, hdr_srcs, True)
            tmp_cubin = cubin_path.with_suffix(f".{os.getpid()}.tmp")
            tmp_cubin.write_bytes(cubin)
            os.replace(tmp_cubin, cubin_path)

        self._handle = self._ext.load_module(cubin)
        self._kernels: Dict[str, CudaKernel] = {}

    def kernel(self, func_name: str, arg_spec: str) -> CudaKernel:
        if func_name not in self._kernels:
            fn = self._ext.get_function(self._handle, func_name)
            self._kernels[func_name] = CudaKernel(self._ext, fn, func_name, arg_spec, mod=self)
        return self._kernels[func_name]

    def __del__(self):
        if getattr(self, "_handle", 0):
            try:
                self._ext.unload_module(self._handle)
            except Exception:
                pass
            self._handle = 0


def load_cu_file(
    cu_path: pathlib.Path | str,
    header_files: Optional[Sequence[pathlib.Path | str]] = None,
    extra_opts: Optional[Sequence[str]] = None,
) -> CudaModule:
    p = pathlib.Path(cu_path)
    headers = {}
    if header_files:
        for hf in header_files:
            hp = pathlib.Path(hf)
            headers[hp.name] = hp.read_text(encoding="utf-8")
    return CudaModule(p.read_text(encoding="utf-8"), name=p.name, headers=headers, extra_opts=extra_opts)
