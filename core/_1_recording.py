import threading
import time
import numpy as np
from pylsl import StreamInlet, resolve_byprop, resolve_streams


class SignalRecorder:
    def __init__(self):
        self.eeg_inlet = None
        self.marker_inlet = None
        self.recording = False
        self.eeg_data, self.eeg_timestamps = [], []
        self.marker_data, self.marker_timestamps = [], []
        self.sfreq = 250.0
        self.n_channels = 8

    def get_available_streams(self, timeout=2.0):
        try:
            streams = resolve_streams(timeout)
            eeg_streams = [s.name() for s in streams if s.type() == 'EEG']
            return eeg_streams
        except Exception:
            return []

    def connect_lsl(self, stream_name=None, timeout=2.0):
        try:
            eeg_streams = resolve_byprop('type', 'EEG', timeout=timeout)
            if not eeg_streams:
                return False, "No LSL EEG stream found"

            selected_stream = eeg_streams[0]
            if stream_name:
                for s in eeg_streams:
                    if s.name() == stream_name:
                        selected_stream = s
                        break

            self.eeg_inlet = StreamInlet(selected_stream)
            self.eeg_inlet.open_stream(timeout=2.0)
            self.sfreq = self.eeg_inlet.info().nominal_srate()

            marker_streams = resolve_byprop('type', 'Markers', timeout=timeout)
            if marker_streams:
                self.marker_inlet = StreamInlet(marker_streams[0])
            return True, "Headset connected"
        except Exception as e:
            return False, f"Cannot connect to LSL: {e}"

    def start_recording(self):
        self.recording = True
        self.eeg_data, self.eeg_timestamps = [], []
        self.marker_data, self.marker_timestamps = [], []

        self.thread = threading.Thread(target=self._record_loop)
        self.thread.daemon = True
        self.thread.start()

    def _record_loop(self):
        while self.recording:
            if self.eeg_inlet:
                samples, timestamps = self.eeg_inlet.pull_chunk(timeout=0.0, max_samples=100)
                if samples:
                    self.eeg_data.extend(samples)
                    self.eeg_timestamps.extend(timestamps)
            if self.marker_inlet:
                sample, timestamp = self.marker_inlet.pull_sample(timeout=0.0)
                if sample is not None:
                    self.marker_data.append(sample)
                    self.marker_timestamps.append(timestamp)
            time.sleep(0.005)

    def stop_recording(self):
        self.recording = False
        if hasattr(self, 'thread'):
            self.thread.join()
        return (
            np.array(self.eeg_data),
            np.array(self.eeg_timestamps),
            np.array(self.marker_data),
            np.array(self.marker_timestamps)
        )
