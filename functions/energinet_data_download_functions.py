import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


def download_day_ahead_prices(start_date: str, end_date: str, limit: int = None) -> pd.DataFrame:
    """
    This function downloads day-ahead electricity prices from the Energinet public API
    """
    base_url = os.getenv("DayAheadPrices_API_URL")
    params = {
        "start": start_date+"T00:00",
        "end": end_date+"T00:00",
        "limit": limit
    }
    # print(base_url)
    response = requests.get( url=base_url, params=params)
    # print(response)
    try:
        data = response.json()
        # print(data)
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e}")
        return pd.DataFrame()
    
    print(f'request successful, total rows: {data['total']}')
    records = data["records"]
    df = pd.DataFrame.from_records(records)
    return df
