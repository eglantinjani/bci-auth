English | [Italiano](README.it.md)

# BCI Auth

User authentication with brain signals: each user is recognized by their P300 response to sound stimuli, recorded with the g.tec Unicorn Hybrid Black EEG headset.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![MNE](https://img.shields.io/badge/MNE-1F5FA6)
![pyRiemann](https://img.shields.io/badge/pyRiemann-555555)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Lab Streaming Layer](https://img.shields.io/badge/Lab%20Streaming%20Layer-555555)
![EEG](https://img.shields.io/badge/EEG-555555)

**Authors:** Eglantin Jani ([@eglantinjani](https://github.com/eglantinjani))

**Period:** June – July 2026

## Context

Project developed for the **Engineering Intelligent Systems** course.

## Demo

<p>
  <img src="docs/images/back.jpg" width="45%" alt="Unicorn headset from behind">
  <img src="docs/images/side.jpg" width="45%" alt="Unicorn headset from the side">
</p>

![ERP grand average of user 1](plots/user1_erp.png)

![Riemann distances and threshold of user 1](plots/user1_distances.png)

## Features

- Auditory oddball paradigm: standard 1000 Hz beeps and rare 2000 Hz target beeps
- EEG recording from the g.tec Unicorn headset over Lab Streaming Layer, with synchronized markers
- Band-pass and notch filtering, epoching and artifact rejection with MNE
- Xdawn spatial filtering on Cz, Pz and Oz and covariance matrices in Riemannian space
- One biometric signature per user and a personal threshold calibrated on the training sessions
- Evaluation with FRR and FAR over genuine and impostor attempts
- Public Sosulski2019 dataset converted to the same 8-channel format

## Hardware

- g.tec Unicorn Hybrid Black EEG headset: 8 channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8) at 250 Hz
- Unicorn Suite with Unicorn LSL, to stream the EEG to the code
- Earphones for the beeps

## Results

7 users, 33 genuine and 198 impostor attempts: **FRR 9.09%** and **FAR 9.09%**.

## Dataset

Users 1–5 come from the public [Sosulski2019](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Sosulski2019.html) auditory oddball dataset, downloaded with MOABB. The script converts the first 60 sessions of each subject to the 8 Unicorn channels and saves 55 to `train/` and 5 to `test/`:

```
pip install moabb
python core/_0_sosulsky.py
```

Users 7 and 9 were recorded with the Unicorn headset and are not included for privacy, like the trained models.

## Installation

Requirements: Python 3, and Unicorn Suite with Unicorn LSL to record new sessions.

```
pip install -r reqs.txt
pip install moabb openpyxl
```

## Usage

1. Download Sosulski2019 into `train/` and `test/`: `python core/_0_sosulsky.py`
2. Record a session with the headset into `sessions/`: `python record_session.py`
3. Copy the recorded sessions into `train/` and `test/`: `python split.py`
4. Train a model for every user and compute FRR and FAR: `python core/_5_evaluate.py`

## Versions

| Branch | Content |
|---|---|
| [`main`](../../tree/main) | Final version |
| [`exam`](../../tree/exam) | Version presented at the exam |

## Structure

```
bci-auth/
├── core/
│   ├── _0_sosulsky.py        # Sosulski2019 download and conversion
│   ├── _1_recording.py       # EEG recording over LSL
│   ├── _2_preprocess.py      # filters, epochs and artifact rejection
│   ├── _3_train.py           # Xdawn, Riemannian signature and threshold
│   ├── _4_test.py            # authentication of a session
│   └── _5_evaluate.py        # FRR and FAR over all users
├── stimuli/                  # beeps, stimulus sequence and LSL markers
├── docs/images/              # photos of the headset
├── plots/                    # ERP and distance plots
├── record_session.py         # session recording
├── split.py                  # train and test split of recorded sessions
├── script.py                 # ERP of a single session
└── reqs.txt                  # dependencies
```

## License

MIT
