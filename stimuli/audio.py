import numpy as np
import sounddevice as sd


class Audio:
    """Generates and plays the standard and deviant beeps."""
    def __init__(self, sample_rate, duration, freq_standard, freq_deviant):
        self.sample_rate = sample_rate
        self.duration = duration
        self.freq_standard = freq_standard
        self.freq_deviant = freq_deviant

    def _create_wav(self, frequency, volume=0.5):
        t = np.linspace(0, self.duration, int(self.sample_rate * self.duration), False)
        wave = volume * np.sin(2 * np.pi * frequency * t)

        # 20 ms fade in and fade out to avoid clicks
        ramp_len = int(self.sample_rate * 0.02)
        ramp = np.ones_like(wave)
        ramp[:ramp_len] = np.linspace(0, 1, ramp_len)
        ramp[-ramp_len:] = np.linspace(1, 0, ramp_len)

        wave = (wave * ramp).astype(np.float32)

        # 50 ms of silence around the beep so Bluetooth headphones wake up in time
        silence = np.zeros(int(self.sample_rate * 0.05), dtype=np.float32)
        final_wave = np.concatenate([silence, wave, silence])

        return final_wave.reshape(-1, 1)

    def generate_standard_beep(self):
        return self._create_wav(self.freq_standard, volume=0.15)

    def generate_deviant_beep(self):
        return self._create_wav(self.freq_deviant, volume=0.5)

    def play_audio(self, standard_wav, deviant_wav, sound_type):
        """sound_type 0 plays the standard beep, 1 the deviant (target) beep."""
        if sound_type == 0:
            sd.play(standard_wav, self.sample_rate)
        else:
            sd.play(deviant_wav, self.sample_rate)
