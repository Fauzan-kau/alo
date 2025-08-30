import pandas as pd

df = pd.read_csv("data/rotten_tomatoes_movies.csv")


def datacleaner(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["rotten_tomatoes_link"])
    df = df.drop(columns=["tomatometer_status"])
    df = df.drop(columns=["tomatometer_count"])
    df = df.drop(columns=["audience_status"])
    df = df.drop(columns=["audience_rating"])
    df = df.drop(columns=["audience_count"])
    df = df.drop(columns=["tomatometer_top_critics_count"])
    df = df.drop(columns=["tomatometer_fresh_critics_count"])
    df = df.drop(columns=["tomatometer_rotten_critics_count"])



    return df

# Load CSV outside the function


# Use the function
movies_df = datacleaner(df)
print(movies_df.head())


