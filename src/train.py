

from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np
import joblib

def train_model(df, target_column):
    
    
    
    X = df.drop(columns=[target_column,'Date'])
    y = df[target_column].values.ravel()
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    model = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=-1)
    
    mae_scores = []
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    
    for train_index, test_index in tscv.split(X):
        
        print(f"Training fold...")
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        
        mae = mean_absolute_error(y_test, predictions)
        mae_scores.append(mae)
    print("Cross Validation MAE:", np.mean(mae_scores))
    model.fit(X,y)   
    
    
    joblib.dump(model,"models/random_forest_model.pkl")
    
    return model
    
    