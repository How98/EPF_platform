"""One imbalance quarter, or --seed-backtest (epf.live.quarter).

    python -m scripts.imbalance_update --help
"""

import sys

from epf.live.quarter import main

if __name__ == "__main__":
    sys.exit(main())
