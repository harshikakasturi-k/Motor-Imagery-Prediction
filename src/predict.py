import mne
from pathlib import Path
import joblib
csp = joblib.load("../models/csp_model.pkl")
svm = joblib.load("../models/svm_model.pkl")
data_path = Path("../dataset/A01T.gdf")

raw = mne.io.read_raw_gdf(
    data_path,
    preload=True
)
raw.pick("eeg")
raw.filter(
    8,
    30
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
X_csp = csp.transform(X)
predictions = svm.predict(X_csp)
label_map = {
    7: "Left Hand",
    8: "Right Hand"
}
for i, pred in enumerate(predictions[:10]):
    print(
        f"Trial {i+1}: {label_map[pred]}"
    )