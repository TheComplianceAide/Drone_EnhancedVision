#!/usr/bin/env python3
"""One Vision: movement, haze, darkness and zoom from one set of small neural nets.  See ONE_VISION.md."""
from venv_bootstrap import maybe_relaunch_into_venv
if __name__ == "__main__":
    maybe_relaunch_into_venv()

from one_vision_app import main

if __name__ == "__main__":
    raise SystemExit(main())
