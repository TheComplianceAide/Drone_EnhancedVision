#!/usr/bin/env python3
"""Clear Air: takes the haze out of the live drone picture.  See CLEAR_AIR.md."""
from venv_bootstrap import maybe_relaunch_into_venv
if __name__ == "__main__":
    maybe_relaunch_into_venv()

from clear_air_app import main

if __name__ == "__main__":
    raise SystemExit(main())
