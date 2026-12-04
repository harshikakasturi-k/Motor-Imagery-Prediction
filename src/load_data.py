import mne
from pathlib import Path

# Path to the dataset
data_path = Path("../dataset/A01T.gdf")

# Load EEG recording
raw = mne.io.read_raw_gdf(data_path, preload=True)

# Print basic information
print(raw)
print(raw.info)
print(raw.ch_names)
print(raw.info["sfreq"])
raw.plot(
    duration=10,
    n_channels=22,
    scalings="auto",
    block=True
)
print(raw.annotations)