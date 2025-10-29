import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from functions.energinet_data_download_functions import download_day_ahead_prices


if __name__ == "__main__":
    start_date = "2023-09-01"
    end_date = "2025-11-01"

    # limit = 1000
    df_prices = download_day_ahead_prices(start_date, end_date)
    print(df_prices)
    print(df_prices.describe())
    df_prices.to_csv("../data/DayAheadPrices_2023-09-01_to_2025-11-01.csv", index=False)