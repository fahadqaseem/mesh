"""Regression test: a process that loads photo2mesh, then torch and open3d, must exit cleanly (see photo2mesh/__init__)."""
import subprocess
import sys

import pytest


def test_clean_exit_with_torch_and_open3d():
    pytest.importorskip("torch")
    pytest.importorskip("open3d")
    r = subprocess.run([sys.executable, "-c", "import photo2mesh, torch, open3d"], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-500:]
