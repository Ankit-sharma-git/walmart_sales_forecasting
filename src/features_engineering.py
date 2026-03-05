import pandas as pd  
def create_time_features(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['week'] = df['Date'].dt.isocalendar().week
    df['day'] = df['Date'].dt.day
    
    return df

def create_lag_features(df, target_column, lag=1):
    df = df.sort_values('Date')
    df[f'{target_column}_lag_{lag}'] = df[target_column].shift(lag)
    df =df.dropna()
    return df

def create_multi_lag(df, target_column, lags=[1,2,3,4,]):
    df=df.sort_values("Date")
    for lag in lags:
        df[f'{target_column}_lag_{lag}'] = df[target_column].shift(lag)
    df = df.dropna()
    return df

def create_rolling_features(df, target_column, window=4):
    df = df.sort_values('Date')
    df[f'{target_column}_rolling_mean_{window}'] = (
        df[target_column].shift(1).rolling(window=window).mean()
    )
    
    df = df.dropna()
    
    return df