"""Deterministic GPU-inline Vulkan layer sorting TLAS instance pointer arrays.

In Isaac Sim 5.1 (RTX SceneDB), per-render GPU warp compaction can permute
32-instance blocks in the TLAS ``arrayOfPointers`` table on every camera update,
causing tie-break flips on coincident double-sided surfaces. This module builds
and activates a minimal Vulkan implicit layer (``VK_LAYER_HANDSON_tlas_sort``)
that sorts the 64-bit pointer array on the GPU immediately before
``vkCmdBuildAccelerationStructuresKHR``, leaving all USD assets, materials,
double-sided flags, lighting, and RTX settings untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

LAYER_NAME = "VK_LAYER_HANDSON_tlas_sort"
LAYER_SOURCE = Path(__file__).with_name("tlas_sort_layer.c")
VALID_MODES = ("asc", "desc", "off")


def make_sort_spirv() -> list[int]:
    """Emit a SPIR-V 1.0 compute shader (local_size_x=1) sorting ``uvec2 data[0..n-1]``."""
    next_id = 1

    def fresh() -> int:
        nonlocal next_id
        i = next_id
        next_id += 1
        return i

    def op(opcode: int, *words: int) -> list[int]:
        return [((len(words) + 1) << 16) | opcode, *words]

    def enc_str(s: str) -> list[int]:
        b = s.encode("utf-8") + b"\x00"
        while len(b) % 4:
            b += b"\x00"
        return list(struct.unpack("<%dI" % (len(b) // 4), b))

    t_void = fresh()
    t_fn = fresh()
    t_u32 = fresh()
    t_bool = fresh()
    t_uvec2 = fresh()
    t_rt_arr = fresh()
    t_buf_struct = fresh()
    t_ptr_uni_buf = fresh()
    t_ptr_uni_uvec2 = fresh()
    t_pc_struct = fresh()
    t_ptr_pc = fresh()
    t_ptr_pc_u32 = fresh()
    t_ptr_fn_u32 = fresh()
    t_ptr_fn_uvec2 = fresh()

    c0 = fresh()
    c1 = fresh()

    v_buf = fresh()
    v_pc = fresh()
    fn_main = fresh()

    l_entry = fresh()
    l_outer_hdr = fresh()
    l_outer_body = fresh()
    l_inner_hdr = fresh()
    l_inner_cmp = fresh()
    l_inner_cont = fresh()
    l_inner_end = fresh()
    l_outer_cont = fresh()
    l_outer_end = fresh()

    v_i = fresh()
    v_j = fresh()
    v_key = fresh()

    p_n = fresh()
    r_n = fresh()
    p_desc = fresh()
    r_desc = fresh()
    r_is_desc = fresh()

    r_iv = fresh()
    r_cond_o = fresh()
    p_key = fresh()
    r_kv = fresh()

    r_jv = fresh()
    r_j_gt_0 = fresh()
    r_jm1 = fresh()
    p_prev = fresh()
    r_pv = fresh()
    r_kv2 = fresh()
    r_p_hi = fresh()
    r_p_lo = fresh()
    r_k_hi = fresh()
    r_k_lo = fresh()
    r_hi_gt = fresh()
    r_hi_eq = fresh()
    r_lo_gt = fresh()
    r_eq_lo_gt = fresh()
    r_is_gt = fresh()
    r_hi_lt = fresh()
    r_lo_lt = fresh()
    r_eq_lo_lt = fresh()
    r_is_lt = fresh()
    r_swap = fresh()

    p_cur = fresh()
    r_jf = fresh()
    p_dst = fresh()
    r_kv3 = fresh()
    r_inext = fresh()

    body: list[int] = []
    body += op(17, 1)  # OpCapability Shader
    body += op(14, 0, 1)  # OpMemoryModel Logical GLSL450
    body += op(15, 5, fn_main, *enc_str("main"))  # OpEntryPoint GLCompute
    body += op(16, fn_main, 17, 1, 1, 1)  # OpExecutionMode LocalSize 1 1 1

    body += op(71, t_rt_arr, 6, 8)  # ArrayStride 8
    body += op(71, t_buf_struct, 3)  # BufferBlock
    body += op(72, t_buf_struct, 0, 35, 0)  # Member 0 Offset 0
    body += op(71, v_buf, 34, 0)  # DescriptorSet 0
    body += op(71, v_buf, 33, 0)  # Binding 0
    body += op(71, t_pc_struct, 2)  # Block
    body += op(72, t_pc_struct, 0, 35, 0)  # Member 0 Offset 0
    body += op(72, t_pc_struct, 1, 35, 4)  # Member 1 Offset 4

    body += op(19, t_void)
    body += op(33, t_fn, t_void)
    body += op(21, t_u32, 32, 0)
    body += op(20, t_bool)
    body += op(23, t_uvec2, t_u32, 2)
    body += op(29, t_rt_arr, t_uvec2)
    body += op(30, t_buf_struct, t_rt_arr)
    body += op(32, t_ptr_uni_buf, 2, t_buf_struct)
    body += op(32, t_ptr_uni_uvec2, 2, t_uvec2)
    body += op(30, t_pc_struct, t_u32, t_u32)
    body += op(32, t_ptr_pc, 9, t_pc_struct)
    body += op(32, t_ptr_pc_u32, 9, t_u32)
    body += op(32, t_ptr_fn_u32, 7, t_u32)
    body += op(32, t_ptr_fn_uvec2, 7, t_uvec2)

    body += op(43, t_u32, c0, 0)
    body += op(43, t_u32, c1, 1)

    body += op(59, t_ptr_uni_buf, v_buf, 2)
    body += op(59, t_ptr_pc, v_pc, 9)

    body += op(54, t_void, fn_main, 0, t_fn)
    body += op(248, l_entry)
    body += op(59, t_ptr_fn_u32, v_i, 7)
    body += op(59, t_ptr_fn_u32, v_j, 7)
    body += op(59, t_ptr_fn_uvec2, v_key, 7)

    body += op(65, t_ptr_pc_u32, p_n, v_pc, c0)
    body += op(61, t_u32, r_n, p_n)
    body += op(65, t_ptr_pc_u32, p_desc, v_pc, c1)
    body += op(61, t_u32, r_desc, p_desc)
    body += op(171, t_bool, r_is_desc, r_desc, c0)
    body += op(62, v_i, c1)
    body += op(249, l_outer_hdr)

    body += op(248, l_outer_hdr)
    body += op(61, t_u32, r_iv, v_i)
    body += op(176, t_bool, r_cond_o, r_iv, r_n)
    body += op(246, l_outer_end, l_outer_cont, 0)
    body += op(250, r_cond_o, l_outer_body, l_outer_end)

    body += op(248, l_outer_body)
    body += op(65, t_ptr_uni_uvec2, p_key, v_buf, c0, r_iv)
    body += op(61, t_uvec2, r_kv, p_key)
    body += op(62, v_key, r_kv)
    body += op(62, v_j, r_iv)
    body += op(249, l_inner_hdr)

    body += op(248, l_inner_hdr)
    body += op(61, t_u32, r_jv, v_j)
    body += op(172, t_bool, r_j_gt_0, r_jv, c0)
    body += op(246, l_inner_end, l_inner_cont, 0)
    body += op(250, r_j_gt_0, l_inner_cmp, l_inner_end)

    body += op(248, l_inner_cmp)
    body += op(130, t_u32, r_jm1, r_jv, c1)
    body += op(65, t_ptr_uni_uvec2, p_prev, v_buf, c0, r_jm1)
    body += op(61, t_uvec2, r_pv, p_prev)
    body += op(61, t_uvec2, r_kv2, v_key)
    body += op(81, t_u32, r_p_hi, r_pv, 1)
    body += op(81, t_u32, r_p_lo, r_pv, 0)
    body += op(81, t_u32, r_k_hi, r_kv2, 1)
    body += op(81, t_u32, r_k_lo, r_kv2, 0)
    body += op(172, t_bool, r_hi_gt, r_p_hi, r_k_hi)
    body += op(170, t_bool, r_hi_eq, r_p_hi, r_k_hi)
    body += op(172, t_bool, r_lo_gt, r_p_lo, r_k_lo)
    body += op(167, t_bool, r_eq_lo_gt, r_hi_eq, r_lo_gt)
    body += op(166, t_bool, r_is_gt, r_hi_gt, r_eq_lo_gt)
    body += op(176, t_bool, r_hi_lt, r_p_hi, r_k_hi)
    body += op(176, t_bool, r_lo_lt, r_p_lo, r_k_lo)
    body += op(167, t_bool, r_eq_lo_lt, r_hi_eq, r_lo_lt)
    body += op(166, t_bool, r_is_lt, r_hi_lt, r_eq_lo_lt)
    body += op(169, t_bool, r_swap, r_is_desc, r_is_lt, r_is_gt)
    body += op(250, r_swap, l_inner_cont, l_inner_end)

    body += op(248, l_inner_cont)
    body += op(65, t_ptr_uni_uvec2, p_cur, v_buf, c0, r_jv)
    body += op(62, p_cur, r_pv)
    body += op(62, v_j, r_jm1)
    body += op(249, l_inner_hdr)

    body += op(248, l_inner_end)
    body += op(61, t_u32, r_jf, v_j)
    body += op(65, t_ptr_uni_uvec2, p_dst, v_buf, c0, r_jf)
    body += op(61, t_uvec2, r_kv3, v_key)
    body += op(62, p_dst, r_kv3)
    body += op(249, l_outer_cont)

    body += op(248, l_outer_cont)
    body += op(128, t_u32, r_inext, r_iv, c1)
    body += op(62, v_i, r_inext)
    body += op(249, l_outer_hdr)

    body += op(248, l_outer_end)
    body += op(253)  # OpReturn
    body += op(56)  # OpFunctionEnd

    header = [0x07230203, 0x00010000, 0, next_id, 0]
    return header + body


def layer_manifest(library_path: Path | str, *, implicit: bool = True) -> dict:
    """Return the Vulkan layer JSON manifest for ``VK_LAYER_HANDSON_tlas_sort``."""
    layer: dict = {
        "name": LAYER_NAME,
        "type": "GLOBAL",
        "library_path": str(library_path),
        "api_version": "1.3.239",
        "implementation_version": "1",
        "description": "Deterministic GPU sort for TLAS arrayOfPointers builds",
    }
    if implicit:
        layer["enable_environment"] = {"VK_TLAS_SORT_ENABLE": "1"}
        layer["disable_environment"] = {"VK_TLAS_SORT_DISABLE": "1"}
    return {"file_format_version": "1.1.2", "layer": layer}


def write_manifests(data_root: Path, library_path: Path) -> tuple[Path, Path]:
    """Write process-local explicit and implicit layer JSON manifests under ``data_root``."""
    lib = library_path.resolve()
    explicit_dir = data_root / "vulkan" / "explicit_layer.d"
    implicit_dir = data_root / "vulkan" / "implicit_layer.d"
    explicit_dir.mkdir(parents=True, exist_ok=True)
    implicit_dir.mkdir(parents=True, exist_ok=True)
    explicit_path = explicit_dir / f"{LAYER_NAME}.json"
    implicit_path = implicit_dir / f"{LAYER_NAME}.json"
    explicit_path.write_text(json.dumps(layer_manifest(lib, implicit=False), indent=2) + "\n")
    implicit_path.write_text(json.dumps(layer_manifest(lib, implicit=True), indent=2) + "\n")
    return explicit_path, implicit_path


def _prepend_path(current: str, value: str, *, sep: str = os.pathsep) -> str:
    parts = [p for p in current.split(sep) if p and p != value]
    return sep.join([value, *parts])


def activate_env(
    env: dict[str, str],
    *,
    library_path: Path,
    data_root: Path,
    mode: str = "asc",
    log_path: Path | None = None,
) -> dict[str, str]:
    """Return a copy of ``env`` configured for Kit's Vulkan loader to load the TLAS sort layer."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported TLAS sort mode {mode!r}; expected one of {VALID_MODES}")
    out = dict(env)
    if mode == "off":
        out.pop("VK_TLAS_SORT_ENABLE", None)
        out["VK_TLAS_SORT_MODE"] = "off"
        out["VK_TLAS_SORT_DISABLE"] = "1"
        return out
    explicit_path, _ = write_manifests(data_root, library_path)
    explicit_dir = str(explicit_path.parent.resolve())
    xdg_root = str(data_root.resolve())
    out.pop("VK_TLAS_SORT_DISABLE", None)
    out["VK_TLAS_SORT_ENABLE"] = "1"
    out["VK_TLAS_SORT_MODE"] = mode
    if log_path is not None:
        out["VK_TLAS_SORT_LOG"] = str(log_path)
    out["XDG_DATA_DIRS"] = _prepend_path(out.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share", xdg_root)
    out["VK_ADD_LAYER_PATH"] = _prepend_path(out.get("VK_ADD_LAYER_PATH", ""), explicit_dir)
    out["VK_LAYER_PATH"] = _prepend_path(out.get("VK_LAYER_PATH", ""), explicit_dir)
    out["VK_INSTANCE_LAYERS"] = _prepend_path(out.get("VK_INSTANCE_LAYERS", ""), LAYER_NAME)
    out["VK_LOADER_LAYERS_ENABLE"] = _prepend_path(out.get("VK_LOADER_LAYERS_ENABLE", ""), LAYER_NAME, sep=",")
    return out


def build_layer(
    destination: Path,
    *,
    source: Path = LAYER_SOURCE,
    compiler: str | None = None,
    vulkan_include: Path | None = None,
    cross_linux_x86_64: bool = False,
) -> dict:
    """Compile ``tlas_sort_layer.c`` into a shared library for Linux x86-64."""
    cc = compiler or shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler (clang or gcc) found on PATH")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="handson-tlas-sort-build-") as td:
        tmp = Path(td)
        obj = tmp / "tlas_sort_layer.o"
        shared = tmp / destination.name
        if cross_linux_x86_64:
            if vulkan_include is None:
                raise ValueError("cross_linux_x86_64 requires vulkan_include pointing to Vulkan headers")
            resource = subprocess.check_output([cc, "-print-resource-dir"], text=True).strip()
            rust = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
            linker, = rust.glob("lib/rustlib/*/bin/rust-lld")
            subprocess.run(
                [
                    cc, "--target=x86_64-unknown-linux-gnu", "-std=c11", "-O2", "-fPIC",
                    "-ffreestanding", "-fno-stack-protector", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror", "-nostdinc",
                    "-isystem", str(Path(resource) / "include"),
                    "-idirafter", str(vulkan_include),
                    "-c", str(source), "-o", str(obj),
                ],
                check=True,
            )
            subprocess.run(
                [
                    str(linker), "-flavor", "gnu", "-shared", "-Bsymbolic",
                    "-z", "noexecstack", "--build-id=sha1",
                    "-soname", destination.name, "-o", str(shared), str(obj),
                ],
                check=True,
            )
        else:
            cmd = [
                cc, "-std=c11", "-O2", "-fPIC", "-fvisibility=hidden",
                "-Wall", "-Wextra", "-Werror", "-shared",
                f"-Wl,-Bsymbolic,-z,noexecstack,-soname,{destination.name}",
            ]
            if vulkan_include is not None:
                cmd += ["-I", str(vulkan_include)]
            cmd += [str(source), "-o", str(shared)]
            subprocess.run(cmd, check=True)
        raw = shared.read_bytes()
        assert raw[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", raw, 16) == (3, 62)
        destination.write_bytes(raw)
    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "elf_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "bytes": destination.stat().st_size,
    }
