import numpy as np
import pandas as pd


class Stimuli:
    """Sequence of beeps and pauses of the oddball paradigm."""
    def __init__(self, n_trials, iti, soa, jitter):
        self.n_trials = n_trials
        self.iti = iti          # pause before each beep
        self.soa = soa          # pause after each beep
        self.jitter = jitter    # random extra pause, so the next beep is not predictable

    def generate_stimuli(self):
        """Random sequence of 0 = standard and 1 = target, with about 20% targets to elicit the P300."""
        sound_ind = np.random.binomial(1, 0.20, self.n_trials)
        trials = pd.DataFrame(dict(
            sound_ind=sound_ind,
            timestamp=np.zeros(self.n_trials)
        ))
        return trials

    def get_iti_duration(self):
        return self.iti + np.random.rand() * self.jitter

    def get_soa_duration(self):
        return self.soa
