# Compare model predictions with the adjudicated clinical annotations
import argparse
import fcntl
import hashlib
from openpyxl import Workbook, load_workbook
from .folds import shared_folds, fold_settings
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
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
    if label not in SUBDOMAIN_TO_DOMAIN and label not in CBT_DOMAINS:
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
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    required = set(KEYS + LABEL_COLUMNS)
    frames = []
    for sheet_name, frame in sheets.items():
        if sheet_name.strip().casefold() == "lists" or frame.dropna(how="all").empty:
            continue
        frame.columns = frame.columns.str.strip()
        frame = frame.rename(columns={"Patient_Code": "Patient_code", "Therapist_Code": "Therapist_code"})
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Sheet '{sheet_name}' is missing columns: {sorted(missing)}")
        frames.append(frame)

    if not frames:
        raise ValueError("No annotation sheets were found.")

    annotations = pd.concat(frames, ignore_index=True)
    annotations = annotations.dropna(how="all", subset=KEYS + LABEL_COLUMNS).copy()
    if annotations[KEYS].isna().any().any():
        raise ValueError("An annotation row has an incomplete utterance key.")
    annotations["Patient_code"] = annotations["Patient_code"].astype(str).str.strip()
    annotations["Therapist_code"] = annotations["Therapist_code"].astype(str).str.strip()
    annotations["Session"] = annotations["Session"].map(lambda value: normalize_integer(value, "Session"))
    annotations["Utterance_id"] = annotations["Utterance_id"].map(lambda value: normalize_integer(value, "Utterance_id"))

    patients = sorted(set(annotations["Patient_code"]))
    if annotations.duplicated(KEYS).any() or any(not code for code in patients):
        raise ValueError("Empty patient code or duplicate utterance key in annotations.")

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

    annotations.attrs["patients"] = patients
    return annotations, excluded

def read_predictions(path: str | Path, required_columns=None) -> pd.DataFrame:
    """Read final model predictions produced from the JSON files."""
    try:
        predictions = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        predictions = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="cp1252")
    predictions.columns = predictions.columns.str.strip()
    predictions = predictions.rename(columns={"Patient_Code": "Patient_code", "Therapist_Code": "Therapist_code"})
    required = set(KEYS + (["Prediction_status", "Selection_source", *PREDICTED_COLUMNS] if required_columns is None else list(required_columns)))
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    if predictions[KEYS].isna().any().any():
        raise ValueError("Missing identifier in prediction file.")
    predictions["Patient_code"] = predictions["Patient_code"].astype(str).str.strip()
    predictions["Therapist_code"] = predictions["Therapist_code"].astype(str).str.strip()
    predictions["Session"] = predictions["Session"].map(lambda value: normalize_integer(value, "Session"))
    predictions["Utterance_id"] = predictions["Utterance_id"].map(lambda value: normalize_integer(value, "Utterance_id"))
    if predictions.duplicated(KEYS).any():
        raise ValueError("Duplicate utterance key in prediction file.")
    return predictions

def to_domains(labels: frozenset[str]) -> frozenset[str]:
    return frozenset(SUBDOMAIN_TO_DOMAIN.get(label, label) for label in labels)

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

def atomic_json_write(path: Path, content: bytes) -> None:
    """Replace one JSON atomically, retaining its original permissions."""
    with NamedTemporaryFile(dir=path.parent, prefix=".annotation-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(content)
        temporary.chmod(path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

@contextmanager
def commit_json_updates(updates: dict):
    """Check all sources before writing and restore committed files on failure."""
    written = []
    try:
        for path, (original, _) in updates.items():
            if path.read_bytes() != original:
                raise ValueError(f"JSON changed during preparation: {path}")
        for path, (original, payload) in updates.items():
            content = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            if path.read_bytes() != original:
                raise ValueError(f"JSON changed during preparation: {path}")
            atomic_json_write(path, content)
            written.append((path, original, content))
        yield
    except BaseException:
        for path, original, content in reversed(written):
            if path.read_bytes() == content:
                atomic_json_write(path, original)
        raise

def link_annotation_jsons(merged: pd.DataFrame, prediction_path: Path, root: Path, split: str,
                          sync_gold: bool) -> tuple[list, dict]:
    """Validate the split and map each consensus label to its source utterance."""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"JSON root does not exist: {root}")
    cache, updates, sources = {}, {}, []
    for row in merged.itertuples(index=False):
        source = Path(str(row.Source_json))
        paths = [source] if source.is_absolute() else [root / source, prediction_path.parent / source, source]
        path = next((p.resolve() for p in paths if p.is_file() and p.resolve().is_relative_to(root)), None)
        if path is None:
            raise FileNotFoundError(f"Source_json is missing or is outside the configured JSON root: {source}")
        if path not in cache:
            original = path.read_bytes()
            payload = json.loads(original.decode("utf-8-sig"))
            items = payload["utterances"]
            by_id = {normalize_integer(item["utterance_id"], "Utterance_id"): item for item in items}
            if len(by_id) != len(items):
                raise ValueError(f"Duplicate utterance IDs in {path.name}.")
            cache[path] = original, payload, by_id
        original, payload, by_id = cache[path]
        if normalize_integer(payload["session"], "Session") != int(row.Session):
            raise ValueError(f"Source_json has a different session for utterance {row.Utterance_uid}.")
        item = by_id.get(int(row.Utterance_id))
        if item is None or (item.get("utterance_uid") and item["utterance_uid"] != row.Utterance_uid):
            raise ValueError(f"Could not match annotated utterance {row.Utterance_uid} in {path.name}.")
        if split == "test":
            if not payload.get("reserved_for_test") or not item.get("selected_for_test_annotation"):
                raise ValueError(f"Utterance {row.Utterance_uid} was not selected for held-out testing.")
            sources.append(item.get("test_selection_source"))
        else:
            if payload.get("reserved_for_test"):
                raise ValueError(f"Utterance {row.Utterance_uid} belongs to a reserved test patient.")
            sources.append(row.Selection_source)
        if sync_gold:
            if item.get("gold_split") not in {None, split}:
                raise ValueError(f"Utterance {row.Utterance_uid} already has a gold label from a different split.")
            gold = sorted(row.Gold_labels)
            if item.get("gold_label") != gold or item.get("gold_split") != split:
                item.update(gold_label=gold, gold_split=split)
                updates[path] = original, payload
    return sources, updates

def match_annotations(annotations, predictions):
    """Match every eligible annotation exactly once by its four identifiers."""
    if annotations.empty:
        raise ValueError("No eligible clinical annotations.")
    rows = annotations[KEYS + ["Gold_labels"]].merge(predictions, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if rows["_merge"].ne("both").any():
        raise ValueError(f"{rows['_merge'].ne('both').sum()} eligible annotations lack matching predictions.")
    rows["Gold_domains"] = rows["Gold_labels"].map(to_domains)
    return rows.drop(columns="_merge")

def sheet_records(book, name):
    if name not in book.sheetnames:
        return []
    values = iter(book[name].values)
    header = next(values)
    return [dict(zip(header, row)) for row in values]

def replace_sheet(book, name, columns, records):
    if name in book.sheetnames:
        del book[name]
    sheet = book.create_sheet(name)
    sheet.append(columns)
    for record in records:
        sheet.append([None if pd.isna(value := record.get(key)) else value for key in columns])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    if name == "metrics":
        for key in ("precision", "recall", "f1", "f1_macro"):
            for cell in list(sheet.columns)[columns.index(key)][1:]:
                cell.number_format = "0.000"

def save_evaluation(rows, excluded, folds, book_path, experiment, stage, cutoffs=()):
    """Score aligned predictions and atomically update one experiment and stage."""
    book_path = Path(book_path)
    if stage not in {"preliminary", "development_cv", "independent_test"}:
        raise ValueError("Unknown evaluation stage.")
    split = "test" if stage == "independent_test" else "development"
    rows = rows.copy()
    rows["Selection_source"] = rows["Selection_source"].map(label_key)
    if not rows["Selection_source"].isin(["random", *CBT_DOMAINS]).all():
        raise ValueError("Each utterance needs its original selection stratum.")
    if rows.empty or rows.duplicated(KEYS).any():
        raise ValueError("Expected a nonempty evaluation set with unique keys.")
    for column in ("Gold_domains", "Predicted_domains"):
        for labels in rows[column]:
            if not isinstance(labels, (set, frozenset)) or not labels or not labels <= set(ALL_DOMAIN_LABELS) or ("other" in labels and len(labels) != 1):
                raise ValueError(f"Expected CBT domains or exclusive OTHER in {column}.")
    random = rows["Selection_source"].eq("random")
    paper = calculate_paper_metrics(rows.loc[~random], rows.loc[random])
    # Positive intervention recall makes the trade-off at the OTHER gate visible.
    sample = rows.loc[random]
    gold = sample.Gold_domains.map(lambda labels: "other" not in labels).astype(bool)
    pred = sample.Predicted_domains.map(lambda labels: "other" not in labels).astype(bool)
    gate = metric_row("random", "intervention", len(sample), int(gold.sum()), int(pred.sum()), int((gold & pred).sum()))
    paper = pd.concat([paper, pd.DataFrame([gate])], ignore_index=True)
    cohort = rows.sort_values(KEYS)[KEYS + ["Gold_domains", "Selection_source"]].copy()
    cohort["Gold_domains"] = cohort.Gold_domains.map(sorted)
    digest = hashlib.sha256(cohort.to_json(orient="values").encode()).hexdigest()
    metrics = paper.assign(experiment=experiment, stage=stage, cohort=digest)
    book_path.parent.mkdir(parents=True, exist_ok=True)
    # Lock a stable file because replacing the workbook changes its inode.
    with book_path.with_suffix(book_path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        book = load_workbook(book_path) if book_path.exists() else Workbook()
        if not book_path.exists():
            del book[book.sheetnames[0]]
        old = sheet_records(book, "metrics")
        if any((r["stage"] == "independent_test") == (stage == "independent_test") and r["cohort"] != digest for r in old):
            raise ValueError("The evaluation cohort, annotations or selection strata changed. Use a separate results workbook.")
        retained = [r for r in old if (r["experiment"], r["stage"]) != (experiment, stage)]
        previous_folds = {r["Patient_code"]: int(r["fold"]) for r in sheet_records(book, "folds")}
        mapping = dict(zip(folds.Patient_code, folds.fold))
        if previous_folds and previous_folds != mapping:
            raise ValueError("The workbook already contains a different patient partition.")
        patients = set(rows.Patient_code) | set(excluded.Patient_code)
        if stage == "independent_test" and (not previous_folds or patients & set(mapping)):
            raise ValueError("Independent test requires registered, disjoint development patients.")
        if stage != "independent_test" and patients - set(mapping):
            raise ValueError("A development patient has no assigned fold.")
        old_cuts = sheet_records(book, "thresholds")
        if experiment == "E1" and stage == "independent_test":
            final = [r["threshold"] for r in old_cuts if r["experiment"] == "E1" and r["scope"] == "final" and r["stage"] == "development_cv"]
            if final != [dict(cutoffs).get("frozen")]:
                raise ValueError("The frozen E1 threshold changed. Restart the test with the saved configuration.")
        if experiment == "E1" and stage == "development_cv":
            tested = [r["threshold"] for r in old_cuts if r["experiment"] == "E1" and r["scope"] == "frozen"]
            if tested and tested != [dict(cutoffs).get("final")]:
                raise ValueError("This workbook already contains a test with a different E1 threshold.")
        if stage == "independent_test" and not any(r["experiment"] == experiment and r["stage"] in {"development_cv", "preliminary"} for r in old):
            raise ValueError("Register development results for this experiment before independent testing.")
        keys = ["experiment", "stage", "sample", "label", "n_utterances", "support", "n_predicted", "n_correct",
                "precision", "recall", "f1", "f1_macro", "cohort"]
        replace_sheet(book, "metrics", keys, retained + metrics.to_dict("records"))
        book["metrics"].column_dimensions["M"].hidden = True
        replace_sheet(book, "folds", ["Patient_code", "fold"], folds.to_dict("records"))
        retained = [r for r in old_cuts if (r["experiment"], r["stage"]) != (experiment, stage)]
        cuts = [dict(experiment=experiment, stage=stage, scope=scope, threshold=value) for scope, value in cutoffs]
        replace_sheet(book, "thresholds", ["experiment", "stage", "scope", "threshold"], retained + cuts)
        retained = [r for r in sheet_records(book, "excluded") if r["split"] != split]
        replace_sheet(book, "excluded", ["split", *KEYS, "exclusion_reason"], retained + excluded.assign(split=split).to_dict("records"))
        with NamedTemporaryFile(dir=book_path.parent, suffix=".xlsx", delete=False) as handle:
            temp = Path(handle.name)
        try:
            book.save(temp)
            os.replace(temp, book_path)
        finally:
            book.close()
            temp.unlink(missing_ok=True)
    print(f"{experiment} | {stage} | {len(rows)} eligible utterances | {book_path}")

def evaluate(annotation_path, prediction_path, output_root=None, annotation_split="development", json_root=None,
             sync_gold=False, *, experiment="E0", workbook=None, config=None):
    """Evaluate final labels from any runner. Development predictions must already be out-of-fold if fitted."""
    stage = "development_cv" if annotation_split == "development" else "independent_test"
    if experiment == "E0" and annotation_split == "development":
        stage = "preliminary"
    book = Path(workbook) if workbook else Path(output_root) / "experiment_results.xlsx"
    annotations, excluded = read_annotations(annotation_path)
    folds = shared_folds(book, annotations.attrs["patients"], stage, *fold_settings(config))
    predictions = read_predictions(prediction_path, ["Selection_source", *PREDICTED_COLUMNS])
    rows = match_annotations(annotations, predictions)
    if experiment not in {"E0", "E1"} and stage == "development_cv":
        if "fold" not in rows:
            raise ValueError("Development predictions must include the held-out patient fold in a fold column.")
        expected = rows["Patient_code"].map(folds.set_index("Patient_code")["fold"])
        if not pd.to_numeric(rows["fold"], errors="raise").eq(expected).all():
            raise ValueError("The prediction fold differs from the shared patient fold.")
    if "Prediction_status" in rows and not rows.Prediction_status.eq("ready").all():
        raise ValueError("Expected final predictions with status ready.")
    updates = {}
    if sync_gold or (annotation_split == "test" and json_root):
        if not json_root or not {"Source_json", "Utterance_uid"} <= set(rows):
            raise ValueError("Gold synchronization requires --json-root, Source_json and Utterance_uid.")
        rows["Selection_source"], updates = link_annotation_jsons(rows, Path(prediction_path), Path(json_root), annotation_split, sync_gold)
    rows["Predicted_domains"] = [to_domains(make_label_set(v)) for v in rows[PREDICTED_COLUMNS].itertuples(index=False, name=None)]
    cuts = []
    if experiment == "E0" and "Threshold" in rows:
        values = pd.to_numeric(rows.Threshold.astype("string").str.replace(",", ".", regex=False), errors="raise").dropna().unique()
        if len(values) > 1:
            raise ValueError("The E0 predictions contain multiple thresholds.")
        if len(values):
            cuts = [("historical", float(values[0]))]
    with commit_json_updates(updates):
        save_evaluation(rows, excluded, folds, book, experiment, stage, cuts)

def main():
    parser = argparse.ArgumentParser(description="Score final multilabel predictions in the shared experiment workbook.")
    parser.add_argument("--experiment", required=False, default="E0")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--workbook")
    output.add_argument("--output-root", help="Directory for experiment_results.xlsx")
    parser.add_argument("--annotation-split", choices=["development", "test"], default="development")
    parser.add_argument("--json-root", type=Path)
    parser.add_argument("--sync-gold", action="store_true")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    evaluate(args.annotations, args.predictions, args.output_root, args.annotation_split, args.json_root,
             args.sync_gold, experiment=args.experiment, workbook=args.workbook, config=args.config)

if __name__ == "__main__":
    main()
