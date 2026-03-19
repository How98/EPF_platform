import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
from pathlib import Path
import sys

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

#!TODO: make a function that from a string name returns the correct api url from the .env file
def get_api_url(api_name_input: str) -> str:
    """
    This function returns the API URL from the .env file based on the api_name
    """
    match api_name_input:
        case "DayAheadPrices":
            api_name = "DayAheadPrices_API_URL"
        case "AfrrEnergyActivations":
            api_name = "AfrrEnergyActivations_API_URL"
        case _:
            raise ValueError(f"API name {api_name_input} not recognized")
    api_url = os.getenv(api_name)
    if api_url is None:
        raise ValueError(f"API URL for {api_name} not found in .env file")
    return api_url

#!TODO: change this function structure to be a general download with the imputs beeing the type of download and the params
def download_data_from_energinet(api_url: str, params: dict) -> pd.DataFrame:
    """
    This function downloads data from the Energinet public API
    """
    response = requests.get(url=api_url, params=params)
    try:
        data = response.json()
        print(f'data keys: {data.keys()}')
    except Exception as e:
        print(f"Error: {e}")
        print(f"Response content: {response.content}")
        sys.exit(1)
        # return pd.DataFrame()

    print(f'request successful, total rows: {data['total']}')
    records = data["records"]
    df = pd.DataFrame.from_records(records)
    return df
'''
def download_day_ahead_prices(start_date: str, end_date: str, limit: int = None) -> pd.DataFrame: # type: ignore
    """
    This function downloads day-ahead electricity prices from the Energinet public API
    """
    base_url = os.getenv("DayAheadPrices_API_URL")
    params = {
        "start": start_date+"T00:00",
        "end": end_date+"T00:00",
        "limit": limit
    }
    response = requests.get(url=base_url, params=params) # type: ignore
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

def download_afrr_energy_activations(start_date: str, end_date: str, limit: int = None) -> pd.DataFrame: # type: ignore
    """
    This function downloads aFRR energy activations from the Energinet public API
    """
    base_url = os.getenv("AfrrEnergyActivations_API_URL")
    params = {
        "start": start_date+"T00:00",
        "end": end_date+"T00:00",
        "limit": limit
    }
    response = requests.get(url=base_url, params=params) # type: ignore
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
'''


