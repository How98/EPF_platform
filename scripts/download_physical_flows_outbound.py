

import sys
from pathlib import Path
# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from functions.entsoe_physical_flows_api import (
    DownloadConfig,
    download_all_outbound_flows,
    load_api_token,
)

def main() -> int:
    api_token = load_api_token(env_path=PROJECT_ROOT / ".env")

    raw_dir = PROJECT_ROOT / "data" / "data_raw" / "physical_transmisions" #ignore the typo in "transmissions" to match existing convention

    config = DownloadConfig(
        api_token=api_token,
        raw_data_dir=raw_dir,
        start_year=2019,
        end_year=2026,
        skip_existing=True,
    )

    print(f"Raw output directory: {config.raw_data_dir}")
    print(f"Year range: {config.start_year}–{config.end_year} (inclusive)\n")

    download_all_outbound_flows(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())