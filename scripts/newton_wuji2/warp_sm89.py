"""Launch the recorded replay driver with Ada-targeted Warp PTX."""
import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    # Restore the original script's imports and arguments, including any table
    # adapter. Configure Warp in this process before Newton loads CUDA kernels.
    sys.argv = sys.argv[1:]
    sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
    import warp

    warp.config.cuda_output = "ptx"
    warp.config.ptx_target_arch = 89
    print("Requested Warp PTX target sm_89", flush=True)
    runpy.run_path(sys.argv[0], run_name="__main__")
