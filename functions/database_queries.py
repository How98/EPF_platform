import duckdb
import pandas as pd
import os
import pathlib as pl

DATABASE_DIR = pl.Path(__file__).parent / "data/database"

def query_database(query: str) -> pd.DataFrame:
    """
    Executes a SQL query on the DuckDB database and returns the results as a pandas DataFrame.

    Args:
        query (str): The SQL query to execute.
    Returns:
        pd.DataFrame: The results of the query as a pandas DataFrame.
    """
    # Connect to the DuckDB database
    conn = duckdb.connect(database=str(DATABASE_DIR / "database.duckdb"), read_only=True)
    
    try:
        # Execute the query and fetch the results into a pandas DataFrame
        result_df = conn.execute(query).fetchdf()
    finally:
        # Close the database connection
        conn.close()
    
    return result_df