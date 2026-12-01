"""Evaluate frozen mDeBERTa NLI with a training-only intervention threshold."""
import argparse
import json
from pathlib import Path
import pandas as pd
from depression_nlp.cbt_taxonomy import INTERVENTION_SUBDOMAINS
from .calculate_threshold import find_best_threshold
from .evaluate_predictions import (CBT_DOMAINS, KEYS, label_key, match_annotations, normalize_label, read_annotations,
                                   read_predictions, save_evaluation, to_domains)
from .folds import fold_settings, read_sheet, shared_folds
TOP = ["Top_label_1", "Top_label_2", "Top_label_3"]

def read_test_scores(root, reference):
    """Read only the utterances marked for the independent test in the canonical JSONs."""
    # Use the same ID-to-code mapping as the held-out cohort selector.
    from .select_test_cohort import key, load_reference
    dyads, _ = load_reference(Path(reference))
    records = []
    for path in sorted(Path(root).rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not data.get("reserved_for_test"):
            continue
        dyad = dyads.get((key(data["patient_id"]), key(data["therapist_id"])))
        if dyad is None:
            raise ValueError(f"No reference dyad for {path.name}.")
        for item in data["utterances"]:
            if not item.get("selected_for_test_annotation"):
                continue
            scores = {label: float(item["label_scores"][label]) for label in INTERVENTION_SUBDOMAINS}
            if not all(0 <= score <= 1 for score in scores.values()):
                raise ValueError(f"Invalid NLI score in {path.name}.")
            # Stable sorting preserves the ranking order of the stored JSON in ties.
            ranking = sorted((label for label in item["label_scores"] if label in scores), key=scores.get, reverse=True)
            record = dict(zip(KEYS, [dyad.patient_code, dyad.therapist_code, int(data["session"]), int(item["utterance_id"])]))
            records.append({**record, "Selection_source": item["test_selection_source"], "Intervention_score": scores[ranking[0]],
                            **dict(zip(TOP, ranking[:3]))})
    if not records:
        raise ValueError("No utterances marked selected_for_test_annotation were found.")
    return pd.DataFrame(records)

def prepare_scores(annotations, predictions):
    rows = match_annotations(annotations, predictions[KEYS + ["Selection_source", "Intervention_score", *TOP]])
    rows["Selection_source"] = rows.Selection_source.map(label_key)
    if not rows.Selection_source.isin(["random", *CBT_DOMAINS]).all():
        raise ValueError("Missing or unknown annotation selection source.")
    rows["Intervention_score"] = pd.to_numeric(rows.Intervention_score.astype("string").str.replace(",", ".", regex=False))
    if not rows.Intervention_score.between(0, 1).fillna(False).all():
        raise ValueError("Expected an intervention score between 0 and 1.")
    ranked = [frozenset(normalize_label(x) for x in values) for values in rows[TOP].itertuples(index=False, name=None)]
    if any(len(labels) != 3 or not labels <= set(INTERVENTION_SUBDOMAINS) for labels in ranked):
        raise ValueError("Each NLI ranking must contain three distinct intervention subdomains.")
    rows["Ranked_domains"] = [to_domains(labels) for labels in ranked]
    return rows

def predict(rows, threshold):
    result = rows.copy()
    result["Predicted_domains"] = [labels if score >= threshold else frozenset({"other"})
                                   for score, labels in zip(rows.Intervention_score, rows.Ranked_domains)]
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "test"])
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", help="Development CSV with raw NLI scores and Top_label_1..3")
    parser.add_argument("--json-root", help="Canonical frozen_deidentified directory for the held-out test")
    parser.add_argument("--reference", help="ID-to-code reference spreadsheet for the held-out test")
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    annotations, excluded = read_annotations(args.annotations)
    stage = "development_cv" if args.phase == "development" else "independent_test"
    n_splits, seed = fold_settings(args.config)
    folds = shared_folds(args.workbook, annotations.attrs["patients"], stage, n_splits, seed)
    if args.phase == "development":
        if not args.predictions:
            parser.error("development requires --predictions")
        raw = read_predictions(args.predictions, ["Selection_source", "Intervention_score", *TOP])
        rows = prepare_scores(annotations, raw).merge(folds, on="Patient_code", validate="many_to_one")
        outputs, cuts = [], []
        for fold in sorted(folds.fold.unique()):
            held_out = rows.fold.eq(fold)
            if not held_out.any():
                raise ValueError(f"Fold {fold} has no eligible development utterances.")
            threshold = find_best_threshold(rows.loc[~held_out])
            outputs.append(predict(rows.loc[held_out], threshold))
            cuts.append((f"fold_{fold}", threshold))
        results = pd.concat(outputs, ignore_index=True)
        if len(results) != len(annotations):
            raise ValueError("Incomplete out-of-fold predictions.")
        cuts.append(("final", find_best_threshold(rows)))
    else:
        if not args.json_root or not args.reference:
            parser.error("test requires --json-root and --reference")
        cuts_table = read_sheet(args.workbook, "thresholds")
        final = cuts_table.query("experiment == 'E1' and stage == 'development_cv' and scope == 'final'") if not cuts_table.empty else cuts_table
        if len(final) != 1:
            raise ValueError("Run E1 development first to freeze the final threshold.")
        threshold = float(final.iloc[0]["threshold"])
        raw = read_test_scores(args.json_root, args.reference)
        annotated_keys = pd.MultiIndex.from_frame(pd.concat([annotations[KEYS], excluded[KEYS]]).drop_duplicates())
        reserved_keys = pd.MultiIndex.from_frame(raw[KEYS])
        if not reserved_keys.is_unique or len(reserved_keys.difference(annotated_keys)) or len(annotated_keys.difference(reserved_keys)):
            raise ValueError("The test workbook must account for every reserved utterance, by consensus label or explicit exclusion.")
        rows = prepare_scores(annotations, raw)
        results, cuts = predict(rows, threshold), [("frozen", threshold)]
    save_evaluation(results, excluded, folds, args.workbook, "E1", stage, cuts)
    print(f"E1 {cuts[-1][0]} threshold: {cuts[-1][1]:.3f}")

if __name__ == "__main__":
    main()