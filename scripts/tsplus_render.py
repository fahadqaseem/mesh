"""TS+'s own render.py, run with our run-time fixes (scripts/tsplus_compat.py) so it can load Blender-format scenes.

Usage (tsplus env, GPU; run from third_party/triangle-splatting2, as for render.py itself):
    python <repo>/scripts/tsplus_render.py --iteration -1 -m <model dir> --skip_train --quiet
Arguments are render.py's. Nothing else changes: same parser, same Scene, same renders under <model>/test/ours_<it>/.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

TSPLUS = Path(__file__).resolve().parents[1] / "third_party" / "triangle-splatting2"
sys.path.insert(0, str(TSPLUS))

from tsplus_compat import patch_blender_reader  # noqa: E402  (scripts/ is sys.path[1] after the insert)

patch_blender_reader()
sys.argv[0] = str(TSPLUS / "render.py")
runpy.run_path(str(TSPLUS / "render.py"), run_name="__main__")
