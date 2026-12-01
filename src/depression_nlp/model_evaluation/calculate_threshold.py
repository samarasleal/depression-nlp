# Choose one E1 intervention cutoff using random training utterances only
import numpy as np
import pandas as pd

def find_best_threshold(training: pd.DataFrame) -> float:
    sample = training.loc[training["Selection_source"].eq("random")]
    positive = sample["Gold_domains"].map(lambda labels: "other" not in labels).to_numpy(dtype=bool)
    scores = sample["Intervention_score"].to_numpy(dtype=float)
    if not positive.any() or positive.all():
        raise ValueError("Each calibration set needs random examples of both OTHER and intervention.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Intervention scores must be finite values between 0 and 1.")

    # Optimize binary macro-F1. Break ties by balanced accuracy, OTHER recall, then higher cutoff.
    best = None
    for step in range(1001):
        threshold = step / 1000
        pred = scores >= threshold
        tp, tn = int((positive & pred).sum()), int((~positive & ~pred).sum())
        errors = int((pred != positive).sum())
        macro_f1 = (2 * tp / (2 * tp + errors) + 2 * tn / (2 * tn + errors)) / 2
        other_recall = tn / (~positive).sum()
        rank = (macro_f1, (tp / positive.sum() + other_recall) / 2, other_recall, threshold)
        if best is None or rank > best:
            best = rank
    return best[-1]

