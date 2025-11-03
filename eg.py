import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Load dataset
df = pd.read_csv('Dataset_new.csv')
df['Date'] = pd.to_datetime(df['Date'], format='%m-%d-%y', errors='coerce')

def forecast_sales(df, product):
    df_product = df[df['Product'] == product]
    df_product = df_product.groupby('Date').agg({'Quantity_Sold': 'sum'}).reset_index()
    df_product = df_product.set_index('Date').resample('M').sum().reset_index()

    df_product['Year'] = df_product['Date'].dt.year
    df_product['Month'] = df_product['Date'].dt.month

    train = df_product[df_product['Year'] < 2019]
    test = df_product[df_product['Year'] >= 2019]

    X_train = train[['Year', 'Month']]
    y_train = train['Quantity_Sold']
    X_test = test[['Year', 'Month']]
    y_test = test['Quantity_Sold']

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    forecast = model.predict(X_test)
    metrics = {
        'MAE': mean_absolute_error(y_test, forecast),
        'RMSE': mean_squared_error(y_test, forecast, squared=False),
        'MAPE': mean_absolute_percentage_error(y_test, forecast) * 100
    }

    result = pd.DataFrame({
        'Date': test['Date'],
        'Actual': y_test,
        'Forecast': forecast
    })

    return {'Forecast': result, 'Metrics': metrics}
# Call the forecast_sales function
forecast_result = forecast_sales(df, df_product)

# Check the columns in forecast_result
print(forecast_result.columns)

# Optionally, print the first few rows to inspect the data
print(forecast_result.head())


