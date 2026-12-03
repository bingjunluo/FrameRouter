#!/usr/bin/env python3
"""Entry point for the FrameRouter implementation."""

from __future__ import annotations

import os.path as osp
import sys

THIS_DIR = osp.abspath(osp.dirname(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from framerouter.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
