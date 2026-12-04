import mne
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from mne.decoding import CSP
data_path = Path("../dataset/A01T.gdf")

raw = mne.io.read_raw_gdf(
    data_path,
    preload=True
)
raw.pick("eeg")
raw.filter(
    l_freq=8,
    h_freq=30
)
events, event_id = mne.events_from_annotations(raw)
event_dict = {
    "left": event_id["769"],
    "right": event_id["770"]
}
epochs = mne.Epochs(
    raw,
    events,
    event_id=event_dict,
    tmin=0,
    tmax=4,
    baseline=None,
    preload=True
)
X = epochs.get_data()
y = epochs.events[:, -1]

print(X.shape)
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
csp = joblib.load("../models/csp_model.pkl")
X_train_csp = csp.transform(X_train)
X_test_csp = csp.transform(X_test)
svm = SVC(
    kernel="linear",
    C=1.0
)
svm.fit(
    X_train_csp,
    y_train
)
y_pred = svm.predict(
    X_test_csp
)
accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"Accuracy: {accuracy * 100:.2f}%")
cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
joblib.dump(
    svm,
    "../models/svm_model.pkl"
)

print("SVM model saved successfully!")