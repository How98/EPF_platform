"""Daily day-ahead job (epf.live.daily).

    python -m scripts.daily_update --help
"""

import sys

from epf.live.daily import main

if __name__ == "__main__":
    sys.exit(main())
