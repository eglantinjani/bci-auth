import os
import sys

# Lets the script import core.* when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.mean import mean_covariance

from core._2_preprocess import load_and_epoch_session


def authenticate(model_user_id, test_file):
    """Accepts the session if its distance from the user signature is within the user threshold."""
    u_str = str(model_user_id)
    model_filename = f"user{u_str}.pkl" if u_str.isdigit() else f"{u_str}.pkl"
    model_path = os.path.join("models", model_filename)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)
    xdawn = model["xdawn"]
    mean_target_cov = model["mean_target_cov"]
    threshold = model["threshold"]

    epochs = load_and_epoch_session(test_file, target_channels=None)
    if '2' not in epochs.event_id:
        return False, {"riemann_dist": float('inf'), "threshold": threshold}

    test_target_epochs = epochs['2'].get_data(copy=True)

    # Cz, Pz and Oz
    ch_data = test_target_epochs[:, [2, 4, 6], :]

    covs = xdawn.transform(ch_data)
    if covs.ndim == 2:
        covs = covs[np.newaxis, :, :]
    mean_test_cov = mean_covariance(covs, metric='riemann')

    mean_dist = distance_riemann(mean_test_cov, mean_target_cov)

    is_authenticated = bool(mean_dist <= threshold)

    metrics = {
        "riemann_dist": round(float(mean_dist), 4),
        "threshold": round(float(threshold), 4)
    }

    return is_authenticated, metrics
