from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

def load_predictions(path=None):
    if path is None:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up two levels to the project root (BreatheEasy)
        project_root = os.path.dirname(os.path.dirname(current_dir))
        path = os.path.join(project_root, 'data', 'predictions', 'forecast.csv')

    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=['utc_date'])
    return df

@app.route('/api/forecast', methods=['GET'])
def get_forecast():
    df = load_predictions()
    if df is None:
        return jsonify({"error": "Forecast data not found"}), 404

    # Convert dataframe to dictionary
    # We want a list of records
    data = df.to_dict(orient='records')
    return jsonify(data)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
