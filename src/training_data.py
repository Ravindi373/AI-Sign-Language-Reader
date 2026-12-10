
import numpy as np

from sklearn.model_selection import (
    GroupShuffleSplit,
    train_test_split
)


def load_data(folder, shape, expected):

    X = []
    y = []
    groups = []

    # Load available dataset files
    for path in sorted(folder.glob("*/*/*.npy")):

        label = path.parent.parent.name

        if label not in expected:
            continue

        arr = np.load(path, allow_pickle=False)

        if arr.shape == shape and np.isfinite(arr).all():

            X.append(arr)
            y.append(label)
            groups.append(path.parent.name)

    # Check whether data is available
    if len(X) == 0:
        raise ValueError(
            f"No valid training data found in {folder}"
        )

    available_letters = set(y)
    missing_letters = set(expected) - available_letters

    # Display dataset information
    print("\n========== DATASET SUMMARY ==========")

    print(f"Total samples: {len(X)}")
    print(f"Available letters: {sorted(available_letters)}")
    print(f"Number of classes: {len(available_letters)}")
    print(f"Participants: {sorted(set(groups))}")

    if missing_letters:
        print(
            f"Missing letters: {sorted(missing_letters)}"
        )
        print("Training with available letters only.")

    # Require at least two classes
    if len(available_letters) < 2:
        raise ValueError(
            "At least two letter classes are required."
        )

    print("\nSamples per letter:")

    for letter in sorted(available_letters):
        print(f"{letter}: {y.count(letter)}")

    print("=====================================\n")

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y),
        np.asarray(groups)
    )


def split(X, y, groups):

    participants = set(groups)
    classes = set(y)

    # Participant-based splitting
    if len(participants) >= 2:

        splitter = GroupShuffleSplit(
            n_splits=30,
            test_size=0.2,
            random_state=42
        )

        for train_idx, test_idx in splitter.split(
            X, y, groups
        ):

            if (
                set(y[train_idx]) == classes
                and set(y[test_idx]) == classes
            ):

                print("Using participant-based splitting.")
                print(f"Training samples: {len(train_idx)}")
                print(f"Testing samples: {len(test_idx)}")

                return train_idx, test_idx

        raise ValueError(
            "Could not split participants with all "
            "available classes in both sets. "
            "Collect each letter from more participants."
        )

    # Single-participant splitting
    # Only suitable for preliminary testing
    print("\nWARNING: Only one participant available.")
    print("Using sample-based splitting.")
    print("Results may not generalize to unseen users.\n")

    indices = np.arange(len(X))

    try:

        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    except ValueError as error:

        raise ValueError(
            "Insufficient samples for train/test splitting. "
            "Collect more samples for each letter."
        ) from error

    print(f"Training samples: {len(train_idx)}")
    print(f"Testing samples: {len(test_idx)}")

    return train_idx, test_idx
