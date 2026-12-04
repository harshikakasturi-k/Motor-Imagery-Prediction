import mne
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split

from mne.decoding import CSP
data_path = Path("../dataset/A01T.gdf")

raw = mne.io.read_raw_gdf(
    data_path,
    preload=True
)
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

print(X.shape)
y = epochs.events[:, -1]

print(y)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(X_train.shape)
print(X_test.shape)
csp = CSP(
    n_components=4,
    log=True,
    norm_trace=False
)
X_train_csp = csp.fit_transform(
    X_train,
    y_train
)
X_test_csp = csp.transform(
    X_test
)
print("Training Features:", X_train_csp.shape)
print("Testing Features:", X_test_csp.shape)
import joblib

joblib.dump(csp, "../models/csp_model.pkl")

print("CSP model saved successfully!")