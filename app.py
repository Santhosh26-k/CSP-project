from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from model import forecast_sales

app = Flask(__name__)

# Load dataset
df = pd.read_csv('Dataset_new.csv')
df['Date'] = pd.to_datetime(df['Date'], format='%m-%d-%y', errors='coerce')


@app.route('/')
def index():
    products = df['Product'].unique()
    return render_template('index.html', products=products)

@app.route('/forecast', methods=['POST'])
def forecast():
    product = request.form['product']
    forecast_result = forecast_sales(df, product)
    
    # Generate graph as base64
    plt.figure(figsize=(10, 6))
    plt.plot(forecast_result['Date'], forecast_result['Actual'], label='Actual Sales')
    plt.plot(forecast_result['Date'], forecast_result['Forecast'], linestyle='--', label='Forecasted Sales', color='orange')
    plt.title(f'Sales Forecast for {product}')
    plt.xlabel('Date')
    plt.ylabel('Quantity Sold')
    plt.legend()
    plt.grid(True)
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    buffer.close()
    
    metrics = forecast_result['Metrics']

    return render_template('forecast.html', product=product, image_base64=image_base64, metrics=metrics)

if __name__ == '__main__':
    app.run(debug=True)
