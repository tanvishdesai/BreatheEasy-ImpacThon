from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import os
import json
import sys

# Ensure src is in python path to import processing modules
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(os.path.join(project_root, 'src'))

try:
    from processing import features
    from processing import train_model as preprocess_script
except ImportError as e:
    print(f"Warning: Could not import processing modules: {e}")

app = Flask(__name__)
CORS(app)

def load_predictions(path=None, demo=False):
    if path is None:
        path = os.path.join(project_root, 'data', 'predictions', 'forecast.csv')

    if demo:
        # For demo mode, we can either load a specific demo file
        # or just use the current forecast but maybe mock some values or ensure it works
        # For now, let's assume there is a demo file or we fallback to forecast
        demo_path = os.path.join(project_root, 'data', 'predictions', 'demo_forecast.csv')
        if os.path.exists(demo_path):
            path = demo_path
        # If demo path doesn't exist, we fallback to normal path but maybe could manipulate data

    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=['utc_date'])
    return df

@app.route('/api/forecast', methods=['GET'])
def get_forecast():
    demo = request.args.get('demo', 'false').lower() == 'true'
    df = load_predictions(demo=demo)
    if df is None:
        return jsonify({"error": "Forecast data not found"}), 404

    # Convert dataframe to dictionary
    data = df.to_dict(orient='records')
    return jsonify(data)

@app.route('/api/run-preprocessing', methods=['POST'])
def run_preprocessing():
    try:
        # Use defaults
        preprocess_script.preprocess(
            cams_file=os.path.join(project_root, "data/raw/cams_latest.nc"),
            era5_file=os.path.join(project_root, "data/raw/era5_latest.nc"),
            openaq_file=os.path.join(project_root, "data/raw/openaq_latest.csv"),
            firms_file=os.path.join(project_root, "data/raw/firms_latest.csv"),
            output_file=os.path.join(project_root, "data/processed/aligned_data.parquet")
        )
        return jsonify({"status": "success", "message": "Preprocessing completed"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/run-training', methods=['POST'])
def run_training():
    try:
        metrics = features.train(
            input_file=os.path.join(project_root, "data/processed/aligned_data.parquet"),
            model_output=os.path.join(project_root, "models/corrector_lgbm.pkl")
        )
        return jsonify({"status": "success", "metrics": metrics})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    metrics_path = os.path.join(project_root, 'models', 'metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No metrics found"}), 404

@app.route('/api/report', methods=['POST'])
def submit_report():
    report_data = request.json
    # In a real app, save to DB. Here we save to a JSON file.
    reports_file = os.path.join(project_root, 'data', 'user_reports.json')
    reports = []
    if os.path.exists(reports_file):
        with open(reports_file, 'r') as f:
            try:
                reports = json.load(f)
            except:
                pass

    reports.append(report_data)

    with open(reports_file, 'w') as f:
        json.dump(reports, f, indent=2)

    return jsonify({"status": "success", "message": "Report submitted"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
