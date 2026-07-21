import os

import joblib
import mne
import numpy as np
from moabb.datasets import Sosulski2019


def create_sosulski():
    dataset = Sosulski2019()

    dir_train = "train"
    dir_test = "test"

    for d in [dir_train, dir_test]:
        if not os.path.exists(d):
            os.makedirs(d)

    print("Downloading Sosulski2019")

    subjects_to_load = [1, 2, 3, 4, 5]
    data_dict = dataset.get_data(subjects=subjects_to_load)

    unicorn_ch_names = ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8']

    for subject_id, sessions in data_dict.items():
        # Sosulski2019 has 60 sessions per subject: 55 for train, 5 for test
        train_cutoff = 55
        test_cutoff = 60

        session_count = 1
        for session_name, runs in sessions.items():
            for run_name, raw in runs.items():
                raw.resample(250.0)
                data = raw.get_data() * 1e6
                ch_names = raw.ch_names

                # Map the dataset channels to the 8 Unicorn channels:
                # P7 and P8 replace PO7 and PO8, Oz is the mean of O1 and O2
                eeg_data_mapped = np.zeros((8, data.shape[1]))
                eeg_data_mapped[0] = data[ch_names.index('Fz')]
                eeg_data_mapped[1] = data[ch_names.index('C3')]
                eeg_data_mapped[2] = data[ch_names.index('Cz')]
                eeg_data_mapped[3] = data[ch_names.index('C4')]
                eeg_data_mapped[4] = data[ch_names.index('Pz')]
                eeg_data_mapped[5] = data[ch_names.index('P7')]
                o1_data = data[ch_names.index('O1')]
                o2_data = data[ch_names.index('O2')]
                eeg_data_mapped[6] = (o1_data + o2_data) / 2.0
                eeg_data_mapped[7] = data[ch_names.index('P8')]

                # (samples, channels), same layout as the recorded sessions
                eeg_data_mapped = eeg_data_mapped.T
                eeg_t = raw.times

                events, event_id_map = mne.events_from_annotations(raw, verbose=False)
                target_id = event_id_map.get('Target')
                nontarget_id = event_id_map.get('NonTarget')

                marker_list = []
                marker_t_list = []
                sfreq = raw.info['sfreq']

                for event in events:
                    sample = event[0]
                    event_type = event[2]

                    if event_type == target_id:
                        marker_list.append(1)
                        marker_t_list.append(sample / sfreq)
                    elif event_type == nontarget_id:
                        marker_list.append(0)
                        marker_t_list.append(sample / sfreq)

                a = {
                    "eeg": eeg_data_mapped.tolist(),
                    "eeg_t": eeg_t.tolist(),
                    "marker": marker_list,
                    "marker_t": marker_t_list
                }

                if session_count <= train_cutoff:
                    output_dir = dir_train
                elif session_count <= test_cutoff:
                    output_dir = dir_test
                else:
                    continue

                filename = os.path.join(output_dir, f"user{subject_id}_session{session_count}.pkl")
                joblib.dump(a, filename)
                print(f"  {filename}")

                session_count += 1

    print("Done")

if __name__ == "__main__":
    create_sosulski()
