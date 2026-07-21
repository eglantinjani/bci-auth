import glob
import os
import sys

# Lets the script import core.* when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from pyriemann.estimation import XdawnCovariances
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.mean import mean_covariance

from core._2_preprocess import load_and_epoch_session


def enroll(user_id):
    train_folder = "train"
    files = glob.glob(os.path.join(train_folder, f"user{user_id}_session*.pkl"))

    if not files:
        print(f"  user{user_id}  no training sessions")
        return

    X_train_raw = []
    y_train = []
    ch_names = None

    for f in files:
        epochs = load_and_epoch_session(f, target_channels=None)
        if ch_names is None:
            ch_names = epochs.ch_names
        if '2' in epochs.event_id:
            X_tgt = epochs['2'].get_data(copy=True)
            X_train_raw.append(X_tgt)
            y_train.extend([2] * len(X_tgt))
        if '1' in epochs.event_id:
            X_ntgt = epochs['1'].get_data(copy=True)
            X_train_raw.append(X_ntgt)
            y_train.extend([1] * len(X_ntgt))

    if not X_train_raw:
        print(f"  user{user_id}  no epochs")
        return

    # (epochs, channels, samples)
    X_train_raw = np.concatenate(X_train_raw, axis=0)
    y_train = np.array(y_train)

    # Cz, Pz and Oz, where the P300 is strongest
    ch_data = X_train_raw[:, [2, 4, 6], :]

    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)

    u_str = str(user_id)
    user_name = f"user{u_str}" if u_str.isdigit() else u_str

    # Xdawn learns 2 spatial filters that maximize the target response over noise,
    # then each epoch becomes a 2x2 covariance matrix
    xdawn = XdawnCovariances(nfilter=2, estimator='oas')
    covs = xdawn.fit_transform(ch_data, y_train)

    target_covs = covs[y_train == 2]
    if len(target_covs) == 0:
        print(f"  user{user_id}  no target epochs")
        return

    # User signature: Riemannian (Fréchet) mean of all target covariances
    mean_target_cov = mean_covariance(target_covs, metric='riemann')

    # Distance of each training session from the signature, used to calibrate the threshold
    session_target_covs = []
    for f in files:
        epochs_s = load_and_epoch_session(f, target_channels=None)
        if '2' in epochs_s.event_id and len(epochs_s['2']) > 0:
            tgt_s = epochs_s['2'].get_data(copy=True)
            ch_s = tgt_s[:, [2, 4, 6], :]

            covs_s = xdawn.transform(ch_s)
            if covs_s.ndim == 2:
                covs_s = covs_s[np.newaxis, :, :]

            mean_cov_s = mean_covariance(covs_s, metric='riemann')
            session_target_covs.append(mean_cov_s)

    dists = [distance_riemann(cov_s, mean_target_cov) for cov_s in session_target_covs]

    mu_gen = np.mean(dists)
    sigma_gen = np.std(dists) if len(dists) > 1 else 0.05

    # Personal threshold: mean + 1.8 standard deviations, kept between 0.20 and 0.90
    raw_threshold = mu_gen + 1.8 * sigma_gen
    threshold = np.clip(raw_threshold, 0.20, 0.90)

    print(f"  user{user_id}  threshold {threshold:.3f}  (mean {mu_gen:.3f}, std {sigma_gen:.3f})")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(range(1, len(dists)+1), dists, color='blue', label='Distanze Sessioni')
    ax.axhline(mu_gen, color='green', linestyle='--', label=f'Media ({mu_gen:.3f})')
    ax.axhline(threshold, color='red', linestyle='-', label=f'Soglia ({threshold:.3f})')
    ax.set_title("Distanze di Riemann e Soglia")
    ax.set_xlabel("Numero Sessione")
    ax.set_ylabel("Distanza dal Centroide")
    ax.legend()
    fig.savefig(os.path.join(plots_dir, f"{user_name}_distances.png"), dpi=100)
    plt.close(fig)

    # Grand average ERP of the target epochs
    target_epochs = X_train_raw[y_train == 2]
    mean_epochs = np.mean(target_epochs, axis=0)

    cz_mean = mean_epochs[2, :]
    pz_mean = mean_epochs[4, :]
    oz_mean = mean_epochs[6, :]

    fig, ax = plt.subplots(figsize=(10, 5))
    time_axis = np.linspace(-200, 800, len(cz_mean))
    ax.plot(time_axis, cz_mean * 1e6, label="Cz")
    ax.plot(time_axis, pz_mean * 1e6, label="Pz")
    ax.plot(time_axis, oz_mean * 1e6, label="Oz")

    ax.set_title(f"ERP Grand Average - User {user_id}")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Ampiezza (µV)")
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(os.path.join(plots_dir, f"{user_name}_erp.png"), dpi=100)
    plt.close(fig)

    os.makedirs("models", exist_ok=True)
    u_str = str(user_id)
    model_filename = f"user{u_str}.pkl" if u_str.isdigit() else f"{u_str}.pkl"
    model_path = os.path.join("models", model_filename)
    joblib.dump({
        "xdawn": xdawn,
        "mean_target_cov": mean_target_cov,
        "threshold": threshold,
        "mu_gen": mu_gen,
        "sigma_gen": sigma_gen,
        "ch_names": ch_names,
        "template_data": mean_epochs * 1e6
    }, model_path)
