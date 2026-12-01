# Reserve new patients and prepare their blinded CBT annotation workbook.
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation

from depression_nlp.cbt_taxonomy import SUBDOMAIN_TO_DOMAIN
from depression_nlp.data_preprocessing.sessions import normalize_integer
from depression_nlp.cbt_taxonomy import ALL_DOMAIN_LABELS, ALL_SUBDOMAIN_LABELS, SUBDOMAIN_TO_DOMAIN
from depression_nlp.cbt_taxonomy import INTERVENTION_DOMAINS as CBT_DOMAINS
from .evaluate_predictions import (KEYS, LABEL_COLUMNS, commit_json_updates, label_key, normalize_label, read_annotations, to_domains)

REFERENCE_COLUMNS = ["Patient_ID", "Patient_Code", "Therapist_ID", "Therapist_Code"]
DOMAIN_LABELS = {domain: [label for label, parent in SUBDOMAIN_TO_DOMAIN.items() if parent == domain]
                 for domain in CBT_DOMAINS}
EXCLUSIONS = {"patient_speech", "sensitive_information"}

@dataclass(frozen=True)
class Dyad:
    patient_id: str
    patient_code: str
    therapist_id: str
    therapist_code: str

@dataclass(frozen=True)
class Session:
    path: Path
    dyad: Dyad
    number: int
    eligible: bool

def key(value) -> str:
    return str(value).strip().casefold()

def load_reference(path: Path) -> tuple[dict, dict]:
    reference = pd.read_excel(path, dtype=str, keep_default_na=False)
    reference.columns = reference.columns.str.strip()
    missing = set(REFERENCE_COLUMNS).difference(reference.columns)
    if missing:
        raise ValueError(f"Reference workbook is missing columns: {sorted(missing)}")
    dyads, patient_codes, patient_ids = {}, {}, {}
    for values in reference[REFERENCE_COLUMNS].itertuples(index=False, name=None):
        codes = [value.strip() for value in values]
        if not all(codes):
            continue
        dyad = Dyad(*codes)
        patient_id, patient_code = key(dyad.patient_id), key(dyad.patient_code)
        if patient_codes.setdefault(patient_code, patient_id) != patient_id or patient_ids.setdefault(patient_id, patient_code) != patient_code:
            raise ValueError("The reference workbook has inconsistent patient IDs or codes.")
        for patient in {patient_id, patient_code}:
            for therapist in {key(dyad.therapist_id), key(dyad.therapist_code)}:
                if dyads.setdefault((patient, therapist), dyad) != dyad:
                    raise ValueError("The reference workbook has an ambiguous patient–therapist mapping.")
    if not dyads:
        raise ValueError("The reference workbook has no complete dyad mappings.")
    return dyads, patient_codes

def previous_patients(paths: list[Path], patient_codes: dict) -> set[str]:
    """Reserve every patient listed previously, including blank or excluded annotations."""
    excluded = set()
    for path in paths:
        found = set()
        for sheet in pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False).values():
            sheet.columns = [key(column) for column in sheet.columns]
            if "patient_code" in sheet:
                found.update(key(code) for code in sheet["patient_code"] if key(code))
        if not found:
            raise ValueError(f"No Patient_code values found in the exclusion workbook: {path.name}")
        if found.difference(patient_codes):
            raise ValueError(f"Some Patient_code values in {path.name} have no exact match in the reference workbook.")
        excluded.update(patient_codes[code] for code in found)
    return excluded

def domain_priority(path: Path) -> tuple[list[str], dict]:
    """Rank domains by the number of eligible consensus utterances carrying each label."""
    annotations, _ = read_annotations(path)
    if len(CBT_DOMAINS) != 3 or annotations.empty:
        raise ValueError("Expected three CBT domains and a nonempty previous consensus workbook.")
    counts = Counter(domain for labels in annotations["Gold_labels"] for domain in to_domains(labels))
    support = {domain: counts[domain] for domain in CBT_DOMAINS}
    return sorted(CBT_DOMAINS, key=lambda domain: (support[domain], domain)), support

def candidates(utterances: list[dict]) -> dict[int, tuple[str, dict]]:
    """Keep scored, nonempty utterances without a recorded exclusion."""
    result = {}
    for item in utterances:
        if (label_key(item.get("exclusion_reason")) in EXCLUSIONS or
                label_key(item.get("exclude_sensitive")) in {"true", "yes", "1", "1_0"} or
                label_key(item.get("speaker_role", item.get("role"))) in {"patient", "patient_speech"} or
                label_key(item.get("exclude_patient_speech")) in {"true", "yes", "1", "1_0"}):
            continue
        story, raw_scores = item.get("text"), item.get("label_scores")
        if not isinstance(story, str) or not story.strip() or not isinstance(raw_scores, dict):
            continue
        try:
            scores = {domain: [float(raw_scores[label]) for label in labels] for domain, labels in DOMAIN_LABELS.items()}
        except (KeyError, TypeError, ValueError):
            continue
        if any(not values or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values) for values in scores.values()):
            continue
        utterance_id = normalize_integer(item["utterance_id"], "Utterance_id")
        if utterance_id in result:
            raise ValueError("A score JSON contains duplicate eligible utterance IDs.")
        result[utterance_id] = (story, {domain: max(values) for domain, values in scores.items()})
    return result

def session_index(root: Path, dyads: dict, excluded: set[str]) -> dict[str, list[Session]]:
    by_patient, seen = defaultdict(list), set()
    unmapped = 0
    for path in sorted(root.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(payload.get("utterances"), list):
            continue
        folder = path.relative_to(root).parts[0]
        dyad = dyads.get((key(payload.get("patient_id")), key(payload.get("therapist_id") or folder)))
        if dyad is None:
            unmapped += 1
            continue
        patient = key(dyad.patient_id)
        if patient in excluded:
            continue
        if payload.get("reserved_for_test"):
            raise ValueError(f"A held-out cohort is already recorded under {root}. Use its saved selection.")
        number = normalize_integer(payload["session"], "Session")
        session_key = (patient, key(dyad.therapist_id), number)
        if session_key in seen:
            raise ValueError(f"More than one JSON was found for a patient–therapist session: {path.name}")
        seen.add(session_key)
        by_patient[patient].append(Session(path, dyad, number, len(candidates(payload["utterances"])) >= 4))
    if unmapped:
        print(f"Skipped {unmapped} session JSONs without a reference-mapped dyad.")
    return by_patient

def choose_utterances(items: dict[int, tuple[str, dict]], targets: list[str], rng: random.Random) -> dict[int, str]:
    """Draw the random utterance first and enrich from the remaining utterances."""
    eligible_ids = sorted(items)
    random_id = rng.choice(eligible_ids)
    choices = {random_id: "random"}
    for domain in targets:
        selected = max((i for i in eligible_ids if i not in choices), key=lambda i: items[i][1][domain])
        choices[selected] = domain
    return choices

def label_options(previous: Path) -> list[str]:
    """Reuse the previous workbook's complete label list when available."""
    with pd.ExcelFile(previous) as workbook:
        name = next((name for name in workbook.sheet_names if key(name) == "lists"), None)
        if name is None:
            return ["Domain 1", "Domain 2", "Domain 3", "OTHER"]
        lists = workbook.parse(name, header=None, dtype=str, keep_default_na=False)
    labels = {}
    for column in lists.columns:
        for value in lists[column]:
            try:
                label = normalize_label(value)
            except ValueError:
                continue
            if label:
                labels.setdefault(label, value)
    for valid in (set(ALL_SUBDOMAIN_LABELS), set(ALL_DOMAIN_LABELS)):
        if valid.issubset(labels):
            return [value for label, value in labels.items() if label in valid]
    return ["Domain 1", "Domain 2", "Domain 3", "OTHER"]

def write_workbook(rows: list[dict], path: Path, options: list[str]) -> None:
    """Keep the original annotation columns and conceal all selection information."""
    book = Workbook()
    book.remove(book.active)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["Patient_code"], row["Therapist_code"])].append(row)
    columns = [*KEYS, "Utterance", *LABEL_COLUMNS, "exclusion_reason"]
    for (patient, therapist), group in sorted(groups.items()):
        title = re.sub(r"[\[\]:*?/\\]", "_", f"{patient}_{therapist}").strip("'")[:31]
        sheet = book.create_sheet(title or "Dyad")
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "A2"
        sheet.append(columns)
        for cell in sheet[1]:
            cell.font = Font(name="Helvetica Neue", size=10, bold=True, color="233B50")
            cell.fill = PatternFill("solid", fgColor="F2F2F2")
        for row in sorted(group, key=lambda r: (r["Session"], r["Utterance_id"])):
            sheet.append([row.get(column) for column in columns])
            for cell in sheet[sheet.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.font = Font(name="Helvetica Neue", size=10)
                cell.alignment = Alignment(vertical="center", wrap_text=cell.column == 5)
            length = sum(max(1, math.ceil(len(line) / 85)) for line in row["Utterance"].splitlines())
            sheet.row_dimensions[sheet.max_row].height = min(360, 14 * max(1, length))
        for letter, width in zip("ABCDEFGHI", (17, 18, 12, 16, 95, 16, 16, 16, 25)):
            sheet.column_dimensions[letter].width = width
        for formula, cells in [("AnnotationLabels", f"F2:H{sheet.max_row}"),
                               ('"patient_speech,sensitive_information"', f"I2:I{sheet.max_row}")]:
            validation = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True)
            sheet.add_data_validation(validation)
            validation.add(cells)
    lists = book.create_sheet("Lists")
    for option in options:
        lists.append([option])
        lists.cell(lists.max_row, 1).data_type = "s"
    lists.sheet_state = "hidden"
    book.defined_names.add(DefinedName("AnnotationLabels", attr_text=f"'Lists'!$A$1:$A${len(options)}"))
    book.save(path)

def reserve_test_cohort(input_root: Path, previous: Path, reference: Path, output_root: Path,
                        extra_exclusions: list[Path], n_patients: int, seed: int) -> None:
    input_root, output_root = input_root.resolve(), output_root.resolve()
    if not input_root.is_dir() or output_root == input_root or input_root in output_root.parents:
        raise ValueError("Use an existing input root and a separate output directory outside it.")
    if output_root.exists():
        raise FileExistsError(f"Use a new output directory: {output_root}")
    if n_patients < 1:
        raise ValueError("The requested patient count must be positive.")
    dyads, codes = load_reference(reference)
    excluded = previous_patients([previous, *extra_exclusions], codes)
    priority, support = domain_priority(previous)
    patients = session_index(input_root, dyads, excluded)
    eligible = {patient: sorted((session for session in sessions if session.eligible), key=lambda s: (s.number, s.path))
                for patient, sessions in patients.items()}
    pool = sorted(patient for patient, sessions in eligible.items() if len({s.number for s in sessions}) >= 3)
    if len(pool) < n_patients:
        raise ValueError(f"Only {len(pool)} new patients have three eligible sessions. Requested {n_patients}.")
    rng = random.Random(seed)
    selected = rng.sample(pool, n_patients)
    output_root.parent.mkdir(parents=True, exist_ok=True)

    rows, manifest, updates = [], [], {}
    with TemporaryDirectory(prefix=".test_cohort_", dir=output_root.parent) as temp:
        stage = Path(temp) / "cohort"
        stage.mkdir(mode=0o700)
        for index, patient in enumerate(selected):
            by_number = {}
            for session in eligible[patient]:
                by_number.setdefault(session.number, session)
            sessions = list(by_number.values())
            visits = [sessions[0], sessions[(len(sessions) - 1) // 2], sessions[-1]]
            # Two balanced sessions and one session with extra targets for the rarer domains.
            enriched = [priority, priority, [priority[0], priority[0], priority[1]]]
            targets = {visit.path: enriched[(index + position) % 3] for position, visit in enumerate(visits)}
            dyad = visits[0].dyad
            manifest.append({"Patient_ID": dyad.patient_id, "Patient_code": dyad.patient_code, "seed": seed})

            for session in patients[patient]:
                original = session.path.read_bytes()
                payload = json.loads(original.decode("utf-8-sig"))
                if payload.get("reserved_for_test"):
                    raise ValueError(f"The session was already reserved: {session.path}")
                items = candidates(payload["utterances"]) if session.path in targets else {}
                if session.path in targets and len(items) < 4:
                    raise ValueError(f"Fewer than four eligible utterances remain in {session.path.name}.")
                choices = choose_utterances(items, targets[session.path], rng) if session.path in targets else {}
                payload.update(reserved_for_test=True, test_cohort_seed=seed, test_domain_support=support,
                               n_selected_for_test_annotation=len(choices))
                for item in payload["utterances"]:
                    utterance_id = normalize_integer(item["utterance_id"], "Utterance_id")
                    source = choices.get(utterance_id)
                    if source is not None:
                        item.update(selected_for_test_annotation=True, test_selection_source=source)
                        rows.append(dict(zip(KEYS, [session.dyad.patient_code, session.dyad.therapist_code,
                                                    session.number, utterance_id]), Utterance=items[utterance_id][0]))
                updates[session.path] = original, payload

        write_workbook(rows, stage / "test_annotation_candidates.xlsx", label_options(previous))
        pd.DataFrame(manifest).to_csv(stage / "reserved_test_patients.csv", index=False, encoding="utf-8-sig")
        if output_root.exists():
            raise FileExistsError(f"The output directory already exists: {output_root}")
        with commit_json_updates(updates):
            stage.rename(output_root)
    print(f"Reserved {len(selected)} new patients and exported {len(rows)} utterances.")
    print(f"Previous consensus support: {support}. Enrichment priority: {', '.join(priority)}.")
    print(f"Outputs saved to {output_root}.")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--previous-annotations", required=True, type=Path)
    parser.add_argument("--exclude-workbook", action="append", default=[], type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--n-patients", default=10, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    reserve_test_cohort(args.input_root, args.previous_annotations, args.reference, args.output_root,
                        args.exclude_workbook, args.n_patients, args.seed)

if __name__ == "__main__":
    main()
