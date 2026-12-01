# Machine Vibration Anomaly Detection

## Problem statement
Machine vibration readings may change when a motor or other machine develops imbalance or mechanical wear. Sensor readings can contain noise, making normal fluctuations difficult to distinguish from unusual patterns. This project applies a Kalman Filter to smooth noisy vibration readings and a Hidden Markov Model (HMM) to classify the machine condition as normal or potentially abnormal. Python-generated simulated data will be used to build and evaluate the prototype.

## Run the project
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `python -m pip install -r requirements.txt`.
4. Run `python main.py`.

## Included files
- `main.py` - Kalman Filter, HMM, evaluation metrics and graph.
- `machine_vibration_data.csv` - 1,000 simulated labelled readings.
- `requirements.txt` - required libraries.

## Important
The dataset is simulated, not collected from a real machine or pipeline. Results demonstrate a Python prototype only. Validate with labelled real sensor data before claiming real-world accuracy. HMM predictions may vary with data and model settings.
