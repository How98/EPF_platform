import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from functions.energinet_data_download_functions import download_data_from_energinet, get_api_url


if __name__ == "__main__":
    start_date = "2025-11-05"
    end_date = "2025-11-06"
    
    # limit = 100000
    # api options: "DayAheadPrices", "AfrrEnergyActivations"
    df_prices = download_data_from_energinet(
        get_api_url("AfrrEnergyActivations"),
        {
            "start": start_date+"T00:00",
            "end": end_date+"T00:00",
            # "limit": limit
        }
    )
    print(df_prices)
    print(df_prices.describe())
    df_prices.to_csv("../data/AfrrEnergyActivations_2025-11-05_to_2025-11-06.csv", index=False)