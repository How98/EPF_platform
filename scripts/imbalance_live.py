"""Live imbalance models: fit | predict | parity (epf.live.models).

    python -m scripts.imbalance_live --help
"""

import sys

from epf.live.models import main

if __name__ == "__main__":
    sys.exit(main())
