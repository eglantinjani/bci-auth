import glob
import os
import random
import shutil


def split_and_copy():
    sessions_dir = "sessions"
    train_dest = "train"
    test_dest = "test"

    os.makedirs(train_dest, exist_ok=True)
    os.makedirs(test_dest, exist_ok=True)

    session_files = sorted(glob.glob(os.path.join(sessions_dir, "user_session*.pkl")))

    if len(session_files) < 7:
        print(f"Only {len(session_files)} sessions in {sessions_dir}, at least 7 needed")
        return

    random.shuffle(session_files)
    train_files = session_files[:4]
    test_files = session_files[4:]

    print("Train")
    for i, f in enumerate(train_files):
        new_name = f"user9_session{i+1}.pkl"
        dest_path = os.path.join(train_dest, new_name)
        shutil.copy(f, dest_path)
        print(f"  {os.path.basename(f)} -> {new_name}")

    print("Test")
    for i, f in enumerate(test_files):
        new_name = f"user9_session{i+5}.pkl"
        dest_path = os.path.join(test_dest, new_name)
        shutil.copy(f, dest_path)
        print(f"  {os.path.basename(f)} -> {new_name}")

if __name__ == "__main__":
    split_and_copy()
