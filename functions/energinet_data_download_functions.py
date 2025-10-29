import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv


def download_day_ahead_prices(start_date: str, end_date: str, limit: int = None) -> pd.DataFrame:
    """
    This function downloads day-ahead electricity prices from the Energinet public API
    """
    base_url = os.getenv("./.env", "DayAheadPrices_API_URL")
    params = {
        "start": start_date,
        "end": end_date,
        "limit": limit
    }
    response = requests.get(base_url, params=params)
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e}")
        return pd.DataFrame()
    
    data = response.json()
    records = data.get('records', [])
    df = pd.DataFrame.from_records(records)
    return df
