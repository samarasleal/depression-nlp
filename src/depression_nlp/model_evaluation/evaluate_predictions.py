# Compare model predictions with the adjudicated clinical annotations
import argparse
import re
from pathlib import Path
import pandas as pd
from depression_nlp.cbt_taxonomy import ALL_DOMAIN_LABELS, LABEL_ALIASES, SUBDOMAIN_TO_DOMAIN
from depression_nlp.data_preprocessing.sessions import normalize_integer

KEYS = ["Patient_code", "Therapist_code", "Session", "Utterance_id"]
LABEL_COLUMNS = ["Label 1", "Label 2", "Label 3"]
PREDICTED_COLUMNS = ["Predicted_label_1", "Predicted_label_2", "Predicted_label_3"]
CBT_DOMAINS = [domain for domain in ALL_DOMAIN_LABELS if domain != "other"]

def label_key(value) -> str:
    """Normalize spreadsheet text and remove the domain prefix."""
    if pd.isna(value):
        return ""
    label = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    return re.sub(r"^domain_[123]_", "", label)


def normalize_label(value) -> str | None:
    """Convert a spreadsheet label to its internal name."""
    label = label_key(value)
    if not label:
        return None
    label = LABEL_ALIASES.get(label, label)
    if label not in SUBDOMAIN_TO_DOMAIN:
        raise ValueError(f"Unknown annotation label: {value}")
    return label

def make_label_set(values) -> frozenset[str]:
    """Create one validated multilabel set."""
    labels = frozenset(label for value in values if (label := normalize_label(value)))
    if "other" in labels and len(labels) > 1:
        raise ValueError("OTHER must not be combined with an intervention label.")
    return labels

def read_annotations(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read and combine every dyad sheet from the annotation workbook."""
    sheets = pd.read_excel(path, sheet_name=None)
    required = set(KEYS + LABEL_COLUMNS)
    frames = []
    for sheet_name, frame in sheets.items():
        if sheet_name.strip().casefold() == "lists" or frame.dropna(how="all").empty:
            continue
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Sheet '{sheet_name}' is missing columns: {sorted(missing)}")
        frames.append(frame)

    if not frames:
        raise ValueError("No annotation sheets were found.")

    annotations = pd.concat(frames, ignore_index=True)
    annotations = annotations.dropna(subset=["Patient_code", "Therapist_code", "Session", "Utterance_id"])
    annotations["Patient_code"] = annotations["Patient_code"].astype(str).str.strip()
    annotations["Therapist_code"] = annotations["Therapist_code"].astype(str).str.strip()
    annotations["Session"] = annotations["Session"].map(lambda value: normalize_integer(value, "Session"))
    annotations["Utterance_id"] = annotations["Utterance_id"].map(lambda value: normalize_integer(value, "Utterance_id"))

    # Record exclusions before parsing clinical labels.
    markers = annotations[LABEL_COLUMNS].apply(lambda column: column.map(label_key))
    if "exclusion_reason" in annotations.columns:
        markers["exclusion_reason"] = annotations["exclusion_reason"].map(label_key)
    patient_speech = markers.eq("patient_speech").any(axis=1)
    sensitive = markers.eq("sensitive_information").any(axis=1)
    if "exclude_sensitive" in annotations.columns:
        sensitive |= annotations["exclude_sensitive"].map(label_key).isin({"true", "yes", "1", "1_0"})
    excluded = pd.concat([
        annotations.loc[patient_speech, KEYS].assign(exclusion_reason="patient_speech"),
        annotations.loc[sensitive, KEYS].assign(exclusion_reason="sensitive_information"),
    ], ignore_index=True).drop_duplicates()

    annotations = annotations.loc[~(patient_speech | sensitive)].copy()
    annotations["Gold_labels"] = [make_label_set(values) for values in annotations[LABEL_COLUMNS].itertuples(index=False, name=None)]

    unannotated = annotations["Gold_labels"].map(len).eq(0)
    if unannotated.any():
        print(f"Skipping {int(unannotated.sum())} rows without clinical labels.")
        annotations = annotations.loc[~unannotated].copy()

    if annotations.duplicated(KEYS).any():
        raise ValueError("The annotation workbook contains duplicated utterance keys.")
    return annotations, excluded

def read_predictions(path: str | Path) -> pd.DataFrame:
    """Read final model predictions produced from the JSON files."""
    try:
        predictions = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        predictions = pd.read_csv(path, sep=None, engine="python", encoding="cp1252")
    predictions.columns = predictions.columns.str.strip()
    predictions = predictions.rename(columns={"Patient_Code": "Patient_code", "Therapist_Code": "Therapist_code"})
    required = set(KEYS + ["Prediction_status", "Selection_source", *PREDICTED_COLUMNS])
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    predictions["Patient_code"] = predictions["Patient_code"].astype(str).str.strip()
    predictions["Therapist_code"] = predictions["Therapist_code"].astype(str).str.strip()
    predictions["Session"] = predictions["Session"].map(lambda value: normalize_integer(value, "Session"))
    predictions["Utterance_id"] = predictions["Utterance_id"].map(lambda value: normalize_integer(value, "Utterance_id"))
    return predictions

def to_domains(labels: frozenset[str]) -> frozenset[str]:
    return frozenset(SUBDOMAIN_TO_DOMAIN[label] for label in labels)

def metric_row(sample: str, label: str, n_utterances: int, support: int, n_predicted: int, n_correct: int) -> dict:
    """Report binary or pooled precision, recall and F1 from label counts."""
    undefined = 0.0 if n_utterances else None
    return {
        "sample": sample, "label": label, "n_utterances": n_utterances,
        "support": support, "n_predicted": n_predicted, "n_correct": n_correct,
        "precision": n_correct / n_predicted if n_predicted else undefined,
        "recall": n_correct / support if support else undefined,
        "f1": 2 * n_correct / (support + n_predicted) if support + n_predicted else undefined,
    }

def label_metrics(frame: pd.DataFrame, sample: str, label: str) -> dict:
    """Count a label once per utterance, including false positives."""
    gold = frame["Gold_domains"].map(lambda domains: label in domains)
    predicted = frame["Predicted_domains"].map(lambda domains: label in domains)
    return metric_row(sample, label, len(frame), int(gold.sum()), int(predicted.sum()), int((gold & predicted).sum()))

def calculate_paper_metrics(enriched: pd.DataFrame, random: pd.DataFrame) -> pd.DataFrame:
    """Summarize domain predictions on enriched utterances and OTHER on random ones."""
    domains = [label_metrics(enriched, "enriched", domain) for domain in CBT_DOMAINS]
    # Sum domain counts for micro scores. Gold OTHER has no positive CBT domain.
    overall = metric_row("enriched", "overall", len(enriched), sum(row["support"] for row in domains),
                         sum(row["n_predicted"] for row in domains), sum(row["n_correct"] for row in domains))
    overall["f1_macro"] = sum(row["f1"] for row in domains) / len(domains) if len(enriched) else None
    return pd.DataFrame([overall, *domains, label_metrics(random, "random", "other")])

def calculate_selection_diagnostics(enriched: pd.DataFrame, random: pd.DataFrame) -> pd.DataFrame:
    """Report target matches and reference class counts for the annotated samples."""
    rows = []
    for target in ["overall", *CBT_DOMAINS]:
        group = enriched if target == "overall" else enriched.loc[enriched["Selection_source"].eq(target)]
        n_selected = len(group)
        n_matches = sum(source in gold for source, gold in zip(group["Selection_source"], group["Gold_domains"]))
        n_gold_other = sum("other" in gold for gold in group["Gold_domains"])
        rows.append({
            "sample": "enriched", "target_domain": target, "n_selected": n_selected, "n_target_matches": n_matches,
            "target_match_rate": n_matches / n_selected if n_selected else None,
            "n_gold_other": n_gold_other, "n_gold_intervention": n_selected - n_gold_other,
        })
    random_other = sum("other" in gold for gold in random["Gold_domains"])
    rows.append({
        "sample": "random", "target_domain": "", "n_selected": len(random), "n_target_matches": None,
        "target_match_rate": None, "n_gold_other": random_other, "n_gold_intervention": len(random) - random_other,
    })
    diagnostics = pd.DataFrame(rows)
    diagnostics["n_target_matches"] = diagnostics["n_target_matches"].astype("Int64")
    return diagnostics

def evaluate(annotation_path: str | Path, prediction_path: str | Path, output_root: str | Path) -> None:
    """Export paper metrics, selection diagnostics and the exclusion audit."""
    annotations, excluded = read_annotations(annotation_path)
    predictions = read_predictions(prediction_path)

    excluded_keys = pd.MultiIndex.from_frame(excluded[KEYS])
    predictions = predictions.loc[~pd.MultiIndex.from_frame(predictions[KEYS]).isin(excluded_keys)]

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    excluded.to_csv(output_root / "excluded_utterances.csv", index=False)
    if annotations.empty:
        raise ValueError("No eligible clinical annotations remain for evaluation.")

    prediction_columns = KEYS + ["Selection_source", "Prediction_status", *PREDICTED_COLUMNS]
    merged = annotations[KEYS + ["Gold_labels"]].merge(
        predictions[prediction_columns], on=KEYS, how="left", validate="one_to_one", indicator=True)
    missing = merged["_merge"].ne("both")
    if missing.any():
        examples = merged.loc[missing, KEYS].head(10)
        raise ValueError(f"Annotations without matching predictions:\n{examples.to_string(index=False)}")

    merged["Selection_source"] = merged["Selection_source"].map(label_key)
    valid_source = merged["Selection_source"].isin(["random", *CBT_DOMAINS])
    if not valid_source.all():
        raise ValueError(f"{int((~valid_source).sum())} eligible utterances have an unknown Selection_source. Expected random or one of {CBT_DOMAINS}.")

    if merged["Prediction_status"].ne("ready").any():
        raise ValueError("Paper metrics require final predictions. Export predictions with the intervention threshold set.")

    merged["Gold_domains"] = merged["Gold_labels"].map(to_domains)
    merged["Predicted_domains"] = [to_domains(make_label_set(values)) for values in merged[PREDICTED_COLUMNS].itertuples(index=False, name=None)]
    random_mask = merged["Selection_source"].eq("random")
    enriched, random = merged.loc[~random_mask], merged.loc[random_mask]
    if random["Predicted_domains"].map(len).eq(0).any():
        raise ValueError("At least one eligible random utterance has no final predicted label.")

    calculate_paper_metrics(enriched, random).to_csv(output_root / "paper_metrics.csv", index=False, float_format="%.3f")
    calculate_selection_diagnostics(enriched, random).to_csv(output_root / "selection_diagnostics.csv", index=False, float_format="%.3f")
    print(f"Evaluated {len(enriched)} enriched and {len(random)} random utterances.")
    print(f"Results saved to {output_root.resolve()}")

def main() -> None:
    """Evaluate model predictions from the command line."""
    parser = argparse.ArgumentParser(description="Report enriched domain metrics and random OTHER metrics for the paper.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    evaluate(annotation_path=args.annotations, prediction_path=args.predictions, output_root=args.output_root)

if __name__ == "__main__":
    main()
