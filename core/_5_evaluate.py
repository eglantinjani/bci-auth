import glob
import os
import re
import sys
from datetime import datetime

import pandas as pd

# Lets the script import core.* when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core._3_train as train_module
import core._4_test as verify_module


def run_evaluation():
    print("Training")

    train_folder = "train"
    test_folder = "test"

    train_files = glob.glob(os.path.join(train_folder, "user*_session*.pkl"))
    users = set()
    for f in train_files:
        m = re.search(r'user(\d+)_session', f)
        if m:
            users.add(int(m.group(1)))
    users = sorted(list(users))

    for u in users:
        train_module.enroll(u)

    print("Evaluation")

    test_files = glob.glob(os.path.join(test_folder, "user*_session*.pkl"))

    results = []

    for test_f in test_files:
        filename = os.path.basename(test_f)
        m = re.search(r'user(\d+)_session', filename)
        if not m:
            continue
        true_user = int(m.group(1))

        for model_user in users:
            is_auth, metrics = verify_module.authenticate(model_user, test_f)
            is_genuine = (true_user == model_user)

            results.append({
                "Model_User": model_user,
                "Test_File": filename,
                "True_User": true_user,
                "Type": "Genuine" if is_genuine else "Impostor",
                "Authenticated": is_auth,
                "Riemann_Dist": metrics["riemann_dist"],
                "Threshold": metrics["threshold"]
            })

    df = pd.DataFrame(results)

    genuines = df[df["Type"] == "Genuine"]
    impostors = df[df["Type"] == "Impostor"]

    frr = (1 - genuines["Authenticated"].mean()) * 100 if len(genuines) > 0 else 0
    far = impostors["Authenticated"].mean() * 100 if len(impostors) > 0 else 0

    print(f"  genuine {len(genuines)} · impostor {len(impostors)}")
    print(f"  FRR {frr:.2f}%  FAR {far:.2f}%")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"results_{timestamp}.xlsx"
    df.to_excel(out_file, index=False)
    print(f"Results saved to {out_file}")

if __name__ == "__main__":
    run_evaluation()
