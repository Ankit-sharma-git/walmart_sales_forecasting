from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import numpy as np

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    
    mae=mean_absolute_error(y_test, predictions)
    rsme = np.sqrt(mean_squared_error(y_test, predictions))
    
    print(f'MAE:{mae}')     

            
    print(f'RSME: {rsme}')
    
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values, label="Predicted")
    plt.legend()
    plt.title("Actual vs Predicted Sales")
    plt.show()
    
    