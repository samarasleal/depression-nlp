# Compare the current OTHER decision and two domain ranking rules
import argparse
from pathlib import Path
import pandas as pd
from .evaluate_predictions import (
    CBT_DOMAINS, KEYS, PREDICTED_COLUMNS, label_key, make_label_set, metric_row,
    read_annotations, read_predictions, to_domains,
)
TOP_COLUMNS = ["Top_label_1", "Top_label_2", "Top_label_3"]

def read_evaluation_rows(annotations_path: str, predictions_path: str) -> pd.DataFrame:
    """Match eligible annotations and predictions by the full utterance key."""
    annotations, excluded = read_annotations(annotations_path)
    predictions = read_predictions(predictions_path)
    columns = ["Selection_source", "Intervention_score", "Prediction_status", *TOP_COLUMNS, *PREDICTED_COLUMNS]
    missing = set(columns).difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    excluded_keys = pd.MultiIndex.from_frame(excluded[KEYS])
    predictions = predictions.loc[~pd.MultiIndex.from_frame(predictions[KEYS]).isin(excluded_keys)]
    rows = annotations[KEYS + ["Gold_labels"]].merge(
        predictions[KEYS + columns], on=KEYS, how="left", validate="one_to_one", indicator=True)
    if rows.empty:
        raise ValueError("No eligible clinical annotations remain.")
    if rows["_merge"].ne("both").any():
        raise ValueError(f"{int(rows['_merge'].ne('both').sum())} eligible annotations have no matching prediction.")
    rows["Selection_source"] = rows["Selection_source"].map(label_key)
    if not rows["Selection_source"].isin(["random", *CBT_DOMAINS]).all():
        raise ValueError("Expected Selection_source to be random or a CBT domain.")
    rows["Gold_domains"] = rows["Gold_labels"].map(to_domains)
    return rows

def balanced_accuracy(gold_other: pd.Series, predicted_other: pd.Series) -> float:
    """Give OTHER and intervention recalls equal weight."""
    return float((predicted_other[gold_other].mean() + (~predicted_other[~gold_other]).mean()) / 2)

def select_threshold(train: pd.DataFrame) -> float:
    """Tune one cutoff by balanced accuracy, breaking ties toward intervention recall."""
    if train["Gold_other"].nunique() != 2:
        raise ValueError("Each threshold training fold needs both OTHER and intervention examples.")
    candidates = sorted({0.0, 1.0, *train["Score"]})
    return max(candidates, key=lambda value: (balanced_accuracy(train["Gold_other"], train["Score"].lt(value)), -value))

def check_other_gate(random: pd.DataFrame) -> list[dict]:
    """Compare the current decision against per-patient out-of-fold calibration."""
    if random["Patient_code"].nunique() < 2:
        raise ValueError("The random sample needs at least two patients for leave-one-patient-out calibration.")
    if random["Prediction_status"].ne("ready").any():
        raise ValueError("The random sample needs final predictions to compare against the current gate.")
    random = random.copy()
    random["Score"] = pd.to_numeric(random["Intervention_score"].astype("string").str.strip().str.replace(",", ".", regex=False), errors="coerce")
    if not random["Score"].between(0, 1).fillna(False).all():
        raise ValueError("The random sample contains missing or invalid Intervention_score values.")
    random["Gold_other"] = random["Gold_domains"].map(lambda labels: "other" in labels)
    final_sets = [make_label_set(values) for values in random[PREDICTED_COLUMNS].itertuples(index=False, name=None)]
    if any(not labels for labels in final_sets):
        raise ValueError("At least one eligible random utterance has no final predicted label.")
    current = pd.Series(["other" in labels for labels in final_sets], index=random.index)
    adjusted = pd.Series(False, index=random.index)
    for patient, test in random.groupby("Patient_code", sort=False):
        train = random.loc[random["Patient_code"].ne(patient)]
        threshold = select_threshold(train)
        adjusted.loc[test.index] = test["Score"].lt(threshold)

    gold = random["Gold_other"]
    rows = []
    for method, predicted in [("current", current), ("adjusted_lopo", adjusted)]:
        result = metric_row("random", "other", len(random), int(gold.sum()), int(predicted.sum()), int((gold & predicted).sum()))
        result.update(task="other_gate", method=method, balanced_accuracy=balanced_accuracy(gold, predicted),
                      intervention_recall=float((~predicted[~gold]).mean()))
        rows.append(result)
    return rows

def check_domain_rankings(rows: pd.DataFrame) -> list[dict]:
    """Compare raw Top 3 against Top 1 using the same clinician-confirmed interventions."""
    interventions = rows.loc[rows["Gold_domains"].map(lambda labels: "other" not in labels)].copy()
    if interventions.empty:
        raise ValueError("Domain ranking requires clinician-confirmed interventions.")
    # Top label 1 is the strongest subdomain score and maps to one CBT domain.
    interventions["top_1"] = interventions[TOP_COLUMNS[0]].map(lambda value: to_domains(make_label_set([value])))
    interventions["top_3"] = [to_domains(make_label_set(values)) for values in interventions[TOP_COLUMNS].itertuples(index=False, name=None)]
    if any(not labels or "other" in labels for labels in interventions["top_1"]):
        raise ValueError("Top_label_1 must contain the highest-scoring CBT subdomain.")
    random = interventions["Selection_source"].eq("random")
    results = []
    for sample, frame in [("enriched", interventions.loc[~random]), ("random", interventions.loc[random])]:
        if frame.empty:
            continue
        gold = frame["Gold_domains"]
        for method in ("top_3", "top_1"):
            predicted = frame[method]
            n_correct = sum(len(actual & guess) for actual, guess in zip(gold, predicted))
            result = metric_row(sample, "cbt_domains", len(frame), int(gold.map(len).sum()), int(predicted.map(len).sum()), n_correct)
            result.update(task="domain_ranking", method=method)
            results.append(result)
    return results

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if output.resolve() == Path(args.predictions).resolve():
        raise ValueError("Choose a separate output file for the diagnostic.")
    rows = read_evaluation_rows(args.annotations, args.predictions)
    random = rows.loc[rows["Selection_source"].eq("random")]
    results = check_other_gate(random) + check_domain_rankings(rows)
    columns = ["task", "sample", "method", "label", "n_utterances", "support", "n_predicted", "n_correct",
               "precision", "recall", "f1", "balanced_accuracy", "intervention_recall"]
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results, columns=columns).to_csv(output, index=False, float_format="%.3f")
    print(f"Diagnostic results saved to {output.resolve()}")

if __name__ == "__main__":
    main()
