# Share one patient-level partition across all development experiments.
from pathlib import Path
import random
import pandas as pd

def read_sheet(book: Path, sheet: str) -> pd.DataFrame:
    if book.is_file():
        with pd.ExcelFile(book, engine="openpyxl") as excel:
            if sheet in excel.sheet_names:
                return pd.read_excel(excel, sheet_name=sheet, dtype=str, keep_default_na=False)
    return pd.DataFrame()

def shared_folds(book: Path, patients, stage: str, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Reuse the saved partition and keep all sessions of a patient together."""
    patients = set(patients)
    saved = read_sheet(book, "folds")
    if not saved.empty:
        saved["fold"] = pd.to_numeric(saved["fold"], errors="raise").astype(int)
        if saved.Patient_code.duplicated().any() or set(saved.fold) != set(range(n_splits)):
            raise ValueError("Invalid patient folds or n_splits differs from the saved partition.")
        known = set(saved.Patient_code)
        if stage == "independent_test" and known & patients:
            raise ValueError("Independent test contains a development patient.")
        if stage != "independent_test" and known != patients:
            raise ValueError("Development patient list differs from the saved partition.")
        return saved
    if stage == "independent_test":
        raise ValueError("Run development first to register its patients and folds.")
    if n_splits < 2 or len(patients) < n_splits:
        raise ValueError("Too few development patients for the requested number of folds.")
    codes = sorted(patients)
    random.Random(seed).shuffle(codes)
    return pd.DataFrame({"Patient_code": codes, "fold": [i % n_splits for i in range(len(codes))]}).sort_values("Patient_code")


def fold_settings(config):
    if config is None:
        return 5, 42
    from depression_nlp.config import load_config
    settings = load_config(config).get("model_evaluation", {}).get("threshold_validation", {})
    if str(settings.get("calibration_source", "random")).lower() != "random":
        raise ValueError("The E1 calibration protocol requires calibration_source: random.")
    n_splits = int(settings.get("n_splits", 5))
    if n_splits != 5:
        raise ValueError("This protocol uses five patient folds.")
    return n_splits, int(settings.get("random_state", 42))
