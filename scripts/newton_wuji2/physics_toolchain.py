"""Check the external physics stack and build the recorded replay process environment."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
LAB_COMMIT = "ffff603eafc6b74264a5261cc0183d6a65390d78"
PACKAGES = {
    "isaacsim": "6.0.1.0",
    "isaaclab": "6.1.14",
    "isaaclab-newton": "0.13.6",
    "warp-lang": "1.15.0",
    "newton": "1.4.0",
    "newton-actuators": "0.1.0",
    "mujoco": "3.10.0",
    "mujoco-warp": "3.10.0.3",
    "torch": "2.10.0+cu128",
    "zarr": "2.18.3",
    "numcodecs": "0.15.1",
}

# File identities recorded in source_runtime_identity.newton_qd_projection.
SOLVER_FILES = {
    "mujoco_warp/_src/forward.py":
        "7df2e1d0d7c768ffa0bf4fe312eaa0b1b97b6c0a682dd88cf3914dd8d4800694",
    "newton/_src/solvers/mujoco/solver_mujoco.py":
        "21518cb725dc1237ab2a66d6215981e3fdc28c84f9bd43f1d703b3120a80bc4b",
}


def _paths(toolchain, overlay, lab):
    default = REPO.parent / "handson-local-state/runtime"
    runtime = Path(os.environ.get("HANDSON_LOCAL_RUNTIME_ROOT", default)).expanduser()
    toolchain = Path(toolchain or os.environ.get(
        "HANDSON_ISAACSIM_NEWTON_TOOLCHAIN_ROOT", runtime / ".handson_isaacsim/toolchain-6.0.1"
    )).expanduser().resolve()
    lab = Path(lab or os.environ.get(
        "HANDSON_PHYSICS_ISAACLAB_SOURCE", toolchain / "IsaacLab-newton-rtx"
    )).expanduser().resolve()
    overlay = Path(overlay or os.environ.get(
        "HANDSON_NEWTON_GPU_TO_GPU_OVERLAY", runtime / "newton-wuji2-recorded-overlay-v1"
    )).expanduser().resolve()
    return toolchain, overlay, lab


def _environment(source_tree, lab, overlay):
    paths = []
    if source_tree and (source_tree / "newton_compat").is_dir():
        paths.append(source_tree / "newton_compat")
    paths.extend(sorted(p for p in (lab / "source").iterdir() if p.is_dir()))
    paths.append(overlay)
    if source_tree:
        paths.extend([source_tree / "dexjoco", source_tree])
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("PYTHON", "DEXJOCO_")) or key in {"AMENT_PREFIX_PATH", "ISAACLAB_PATH"}:
            del env[key]
    env.update(
        PYTHONPATH=os.pathsep.join(str(p) for p in paths),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PXR_WORK_THREAD_LIMIT="1",
        DEXJOCO_NEWTON_LEGACY_LAB=str(lab),
        DEXJOCO_NEWTON_GPU_TO_GPU_OVERLAY=str(overlay),
    )
    if source_tree:
        env["DEXJOCO_ROOT"] = str(source_tree)
    return env


def _probe(origin_roots):
    """Executed by the same Python and with the same module search path as replay."""
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"Isaac Sim 6.0.1 requires Python 3.12; found {sys.version.split()[0]}")
    for name, expected in PACKAGES.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f"{name}: expected {expected}, found {actual}")
    for name, root in origin_roots.items():
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin or not Path(spec.origin).resolve().is_relative_to(root):
            origin = spec.origin if spec else None
            raise ValueError(f"{name}: expected a module under {root}, found {origin}")
    for name, expected in SOLVER_FILES.items():
        path = origin_roots["newton"] / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Recorded Newton solver checksum mismatch: {path}. Run "
                             "bash scripts/install_newton_gpu_to_gpu_overlay.sh --recorded-physics")


def command(source_tree, argv, *, toolchain=None, overlay=None, lab=None):
    """Return (argv, environment) after a lightweight qualification in the target interpreter."""
    toolchain, overlay, lab = _paths(toolchain, overlay, lab)
    python = toolchain / "env/bin/python"
    if not python.is_file():
        raise ValueError(f"Isaac Sim Python missing: {python}. Run bash scripts/install_isaacsim_newton_runtime.sh")
    if not (lab / "source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py").is_file():
        raise ValueError(f"Missing Isaac Lab Newton sources under {lab}; supply --lab")
    head = subprocess.run(["git", "-C", str(lab), "rev-parse", "HEAD"], text=True, capture_output=True)
    if head.returncode or head.stdout.strip() != LAB_COMMIT:
        raise ValueError(f"Expected the Isaac Lab checkout at {LAB_COMMIT} under {lab}")
    if not overlay.is_dir():
        raise ValueError(f"No recorded solver overlay at {overlay}. Run "
                         "bash scripts/install_newton_gpu_to_gpu_overlay.sh --recorded-physics")
    source_tree = Path(source_tree).resolve() if source_tree else None
    env = _environment(source_tree, lab, overlay)
    prefix = python.parent.parent.resolve()
    roots = {
        "isaaclab": lab / "source",
        "isaaclab_newton": lab / "source",
        "isaacsim": prefix,
        "torch": prefix,
        "zarr": prefix,
        "numcodecs": prefix,
        "warp": overlay,
        "newton": overlay,
        "mujoco": overlay,
        "mujoco_warp": overlay,
    }
    if source_tree:
        roots["dexjoco"] = source_tree / "dexjoco"
    probe = [str(python), str(Path(__file__).resolve()), "--probe",
             *(f"{name}={root}" for name, root in roots.items())]
    checked = subprocess.run(probe, env=env, text=True, capture_output=True)
    if checked.returncode:
        raise ValueError(checked.stderr.strip() or "Newton toolchain qualification failed")
    return [str(python), *argv], env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--probe", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.probe:
            _probe({key: Path(value) for key, value in (item.split("=", 1) for item in args.probe)})
        else:
            command(None, [], toolchain=args.toolchain, overlay=args.overlay, lab=args.lab)
            print("Recorded Newton + Wuji2 toolchain ready.")
    except (ValueError, OSError, importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
