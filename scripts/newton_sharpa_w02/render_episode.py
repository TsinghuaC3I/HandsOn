#!/usr/bin/env python3
"""Render measured W02 poses with the shared HandsOn three-camera pipeline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "newton_render"))
from render import arguments, check_video, main

if __name__ == "__main__":
    main("sharpa")
