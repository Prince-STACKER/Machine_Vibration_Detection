from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_FILE = Path(__file__).with_name("machine_vibration_data.csv")


def kalman_filter_1d(values, process_variance=1e-5, measurement_variance=0.01):
    values = np.asarray(values, dtype=float)
    estimates = np.zeros(len(values))
    estimates[0] = values[0]
    error = 1.0
    for i in range(1, len(values)):
        predicted = estimates[i-1]
        predicted_error = error + process_variance
        gain = predicted_error / (predicted_error + measurement_variance)
        estimates[i] = predicted + gain * (values[i] - predicted)
        error = (1-gain) * predicted_error
    return estimates


def map_states_to_labels(states, labels):
    mapping = {}
    for state in np.unique(states):
        vals, counts = np.unique(labels[states == state], return_counts=True)
        mapping[state] = vals[np.argmax(counts)]
    return mapping


def main():
    df = pd.read_csv(DATA_FILE)
    raw = df["vibration_reading"].to_numpy(dtype=float)
    labels = df["condition"].to_numpy()
    filtered = kalman_filter_1d(raw, process_variance=1e-05, measurement_variance=0.01)

    # Chronological split: first 70% for training, last 30% for testing.
    split = int(len(df) * 0.70)
    X_train = filtered[:split].reshape(-1, 1)
    X_test = filtered[split:].reshape(-1, 1)
    y_train, y_test = labels[:split], labels[split:]

    model = GaussianHMM(n_components=2, covariance_type="diag",
                        n_iter=300, random_state=42)
    model.fit(X_train)

    train_states = model.predict(X_train)
    mapping = map_states_to_labels(train_states, y_train)
    test_states = model.predict(X_test)
    predictions = np.array([mapping.get(s, "Unknown") for s in test_states])

    print("\n=== MACHINE VIBRATION ANOMALY DETECTION ===")
    print("Records:", len(df), "| Train:", split, "| Test:", len(df)-split)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (labels: ['Abnormal', 'Normal']):")
    print(confusion_matrix(y_test, predictions, labels=['Abnormal', 'Normal']))

    time = df["time_step"].to_numpy()
    test_time = time[split:]
    plt.figure(figsize=(12, 5))
    plt.plot(time, raw, alpha=0.35, label="Raw readings")
    plt.plot(time, filtered, linewidth=1.5, label="Kalman-filtered readings")
    abnormal_label = "Abnormal"
    actual = labels == abnormal_label
    plt.scatter(time[actual], filtered[actual], s=12, label="Known simulated event")
    predicted_event = predictions == abnormal_label
    plt.scatter(test_time[predicted_event], filtered[split:][predicted_event],
                marker="x", s=35, label="HMM predicted event (test)")
    plt.axvline(time[split], linestyle="--", label="Train/test boundary")
    plt.xlabel("Time step")
    plt.ylabel("Vibration reading (simulated units)")
    plt.title("Machine Vibration Anomaly Detection - Kalman Filter + HMM")
    plt.legend()
    plt.tight_layout()
    output = Path(__file__).with_name("machine_vibration_results.png")
    plt.savefig(output, dpi=150)
    print("\nSaved graph:", output)
    plt.show()

if __name__ == "__main__":
    main()
