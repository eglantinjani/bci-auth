import glob
import os
import sys
import time

import joblib
import numpy as np
import pylsl

from core._1_recording import SignalRecorder

sys.path.append(os.path.join(os.path.dirname(__file__), 'stimuli'))
from audio import Audio
from marker import Marker
from stimuli import Stimuli


def get_next_session_num(username):
    existing = glob.glob(os.path.join("sessions", f"{username}_session*.pkl"))
    if not existing:
        return 1
    nums = []
    for f in existing:
        try:
            basename = os.path.basename(f)
            num_part = basename.replace(f"{username}_session", "").replace(".pkl", "")
            nums.append(int(num_part))
        except ValueError:
            pass
    return max(nums) + 1 if nums else len(existing) + 1

def run_acquisition():
    print("BCI Auth · recording")
    username = input("User name: ").strip()
    if not username:
        print("User name cannot be empty")
        return

    try:
        n_trials = int(input("Number of beeps [150]: ") or 150)
    except ValueError:
        print("Invalid number, using 150")
        n_trials = 150

    rec = SignalRecorder()
    success_lsl, msg_lsl = rec.connect_lsl(timeout=3.0)

    if not success_lsl:
        print(f"{msg_lsl}: start Unicorn Suite or the LSL streamer")
        return

    print(f"{msg_lsl} ({rec.sfreq:.0f} Hz)")

    stim_gen = Stimuli(n_trials=n_trials, iti=0.8, soa=0.4, jitter=0.2)
    aud = Audio(sample_rate=44100, duration=0.1, freq_standard=1000, freq_deviant=2000)

    standard_wav = aud.generate_standard_beep()
    deviant_wav = aud.generate_deviant_beep()
    trials = stim_gen.generate_stimuli()

    try:
        marker_sender = Marker()
    except Exception as e:
        print(f"LSL marker stream not available ({e}), markers are still saved")
        marker_sender = None

    input("Put on the headset and press Enter. Count the high beeps.")

    rec.start_recording()

    local_markers = []
    local_marker_ts = []

    for i in range(n_trials):
        sound_type = trials.iloc[i]['sound_ind']

        iti_dur = stim_gen.get_iti_duration()
        time.sleep(iti_dur)

        aud.play_audio(standard_wav, deviant_wav, sound_type)

        if marker_sender:
            marker_sender.send_marker(sound_type)

        local_markers.append([sound_type])
        local_marker_ts.append(pylsl.local_clock())

        soa_dur = stim_gen.get_soa_duration()
        time.sleep(soa_dur)

        tipo_str = "target" if sound_type == 1 else "standard"
        print(f"Beep {i+1}/{n_trials} · {tipo_str} · {len(rec.eeg_data)} samples  ", end="\r")

        # Stop early if the headset is not sending data
        if i == 8 and len(rec.eeg_data) == 0:
            print("\nNo EEG data received")
            rec.stop_recording()
            return

    print()
    time.sleep(1.0)

    eeg, eeg_t, _, _ = rec.stop_recording()
    marker = np.array(local_markers)
    marker_t = np.array(local_marker_ts)

    if len(eeg) == 0 or len(marker) == 0:
        print("Nothing recorded")
        return

    os.makedirs("sessions", exist_ok=True)
    sess_num = get_next_session_num(username)
    session_data = {
        "eeg": eeg,
        "eeg_t": eeg_t,
        "marker": marker,
        "marker_t": marker_t,
        "sfreq": rec.sfreq
    }

    file_path = os.path.join("sessions", f"{username}_session{sess_num}.pkl")
    joblib.dump(session_data, file_path)

    print(f"Saved {file_path} · {len(marker)} beeps · {eeg.shape[1]} channels · {len(eeg)/rec.sfreq:.0f} s")

if __name__ == "__main__":
    run_acquisition()
