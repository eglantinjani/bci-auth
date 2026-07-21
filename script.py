import joblib
import mne
import numpy as np


FILE_PATH = "sessions/user_session1.pkl"
a = joblib.load(FILE_PATH)

TARGET_CHANNEL = 'Pz'


eeg = np.asarray(a["eeg"], dtype=np.float64)[:, 0:8].T
eeg_timestamps = np.asarray(a["eeg_t"], dtype=np.float64)

marker = (np.asarray(a["marker"], dtype=int).squeeze()) + 1
marker_timestamps = np.asarray(a["marker_t"], dtype=np.float64).squeeze()

sfreq = 250
ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
ch_types = ["eeg"] * 8

# MNE works in volts
eeg = eeg * 1e-6

info = mne.create_info(
    ch_names=ch_names,
    sfreq=sfreq,
    ch_types=ch_types,
)
raw = mne.io.RawArray(
    eeg,
    info,
    verbose=True,
)

raw.filter(1.0, 20.0)

# EEG sample closest in time to each marker
events_list = []
for i, m_t in enumerate(marker_timestamps):
    sample_idx = np.argmin(np.abs(eeg_timestamps - m_t))
    events_list.append([sample_idx, 0, marker[i]])

events = np.array(events_list)
event_id = {'1': 1, '2': 2}

# Keep only the first marker on the same sample
_, unique_indices = np.unique(events[:, 0], return_index=True)
events = events[np.sort(unique_indices)]
print(f"Events: {len(events)}")

reject_criteria = dict(eeg=75e-6)
baseline = (-0.1, 0)

epochs = mne.Epochs(raw,
                    events,
                    event_id,
                    tmin=baseline[0],
                    tmax=0.8,
                    baseline=baseline,
                    reject=reject_criteria,
                    preload=True)

epochs.apply_baseline()

epochs_deviant = epochs['2']
epochs_standard = epochs['1']
print(f"Epochs: {len(epochs_deviant)} target · {len(epochs_standard)} standard")

dropped_epochs = len(events) - len(epochs)
print(f"Kept {len(epochs)} · dropped {dropped_epochs}")

standard = epochs_standard.average()
oddball = epochs_deviant.average()

mne.viz.plot_compare_evokeds(dict(Standard=standard,
                                  Target=oddball),
                             picks=TARGET_CHANNEL,
                             title=f'ERP - Canale {TARGET_CHANNEL}')