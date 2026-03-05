from src.data_loader import load_data
from src.features_engineering import (
    create_time_features,
    create_multi_lag,
    create_rolling_features
)
from src.train import train_model

def main():
    df =load_data("dataset/train.csv")
    
    df = create_time_features(df)
    
    df = create_multi_lag(df, "Weekly_Sales", lags=[1,2,3,4])
    
    df = create_rolling_features(df, 'Weekly_Sales', window=4)
    
    model = train_model(df, 'Weekly_Sales')
    
    
    
    
if __name__ == "__main__":
    main()