import joblib
import mne
import numpy as np


def load_and_epoch_session(file_path, target_channels=['Cz', 'Pz', 'Oz']):
    """Loads a session, filters it and returns its epochs (1 = standard, 2 = target)."""
    a = joblib.load(file_path)

    eeg = np.asarray(a["eeg"], dtype=np.float64)[:, 0:8].T
    eeg_timestamps = np.asarray(a["eeg_t"], dtype=np.float64)
    # Saved markers are 0 = standard and 1 = target, shifted to 1 and 2 for MNE
    marker = (np.asarray(a["marker"], dtype=int).squeeze()) + 1
    marker_timestamps = np.asarray(a["marker_t"], dtype=np.float64).squeeze()

    # Unicorn headset: 250 Hz, 8 channels of the 10-20 system
    sfreq = 250
    ch_names = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
    ch_types = ["eeg"] * 8

    # MNE works in volts
    eeg = eeg * 1e-6

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(eeg, info, verbose=False)
    raw.set_montage("standard_1020", on_missing='ignore')

    raw.filter(1.0, 20.0, verbose=False)
    raw.notch_filter(50.0, verbose=False)

    # EEG sample closest in time to each marker
    events_list = []
    for i, m_t in enumerate(marker_timestamps):
        sample_idx = np.argmin(np.abs(eeg_timestamps - m_t))
        events_list.append([sample_idx, 0, marker[i]])

    events = np.array(events_list)
    # LSL jitter can put two markers on the same sample: keep only the first
    if len(events) > 0:
        _, unique_indices = np.unique(events[:, 0], return_index=True)
        events = events[np.sort(unique_indices)]

    event_id = {'1': 1, '2': 2}

    # Epochs with amplitude over 75 µV are artifacts and get dropped
    reject_criteria = dict(eeg=75e-6)

    # Epochs from -100 to 800 ms, baseline on the 100 ms before the stimulus
    epochs = mne.Epochs(raw, events, event_id, tmin=-0.1, tmax=0.8,
                        baseline=(-0.1, 0), preload=True, reject=reject_criteria,
                        verbose=False)

    if target_channels:
        epochs = epochs.pick(target_channels)

    return epochs
