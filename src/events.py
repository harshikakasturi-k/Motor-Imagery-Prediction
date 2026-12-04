import mne
from pathlib import Path

data_path = Path("../dataset/A01T.gdf")

raw = mne.io.read_raw_gdf(
    data_path,
    preload=True
)
print(raw.annotations)
events, event_id = mne.events_from_annotations(raw)
print(events)
print(event_id)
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
print(epochs)
import matplotlib.pyplot as plt

epochs.plot()
plt.show()
print(epochs.events[:, -1])
print(epochs.get_data().shape)
