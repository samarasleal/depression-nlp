# Longitudinal Multimodal Modeling of Therapist–Patient Interactions in CBT

This project investigates how therapist interventions relate to patients' evolving vocal states and whether longitudinal therapist–patient interaction patterns are associated with clinical outcomes during Cognitive Behavioral Therapy (CBT).

## Research Objectives

- **RQ1 — Therapist adaptation:** How does the therapist's intervention profile relate to the patient's vocal state within each session?
- **RQ2 — Longitudinal dynamics:** How do patient vocal states and therapist interventions relate to subsequent changes in the patient's vocal state?
- **RQ3 — Clinical outcomes:** Do longitudinal interaction patterns distinguish patients with favorable and unfavorable clinical outcomes?

## Methodological Framework

For each therapy session *t*:

- **A(t):** Patient acoustic representation based exclusively on non-lexical speech information.
- **T(t):** Therapist intervention profile extracted from speech transcripts using NLP.
- **ΔA(t):** Change in patient vocal state between consecutive sessions, defined as A(t+1) − A(t).
- **Y:** Clinical outcome.

The framework integrates these representations across eight CBT sessions to investigate therapist adaptation, temporal dynamics, and clinical outcome prediction.

## Requirements

- Python 3.10+
- FFmpeg
- GNU Make
- Access to `pyannote/speaker-diarization-community-1`
- Hugging Face read token

Speaker diarization runs locally after model download. Session audio is not sent to a hosted diarization API.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Configure `.env` with the environment-specific paths and credentials before running the pipeline.

## Configuration

| File | Responsibility |
|---|---|
| `.env` | Environment-specific paths and credentials |
| `configs/pipeline.yaml` | Acoustic processing and modeling parameters |
| `configs/cbt_screening.yaml` | CBT intervention screening |
| `pyproject.toml` | Dependencies and CLI entry points |
| `Makefile` | Pipeline execution |

## Pipeline Execution

All commands should be executed from the project root.

### Phase 1 — Data Preparation

```bash
make features
make screening
make deidentify
make annotation
```

| Command | Description |
|---|---|
| `features` | Speaker diarization, acoustic feature extraction and therapist transcription |
| `screening` | CBT intervention screening and candidate selection |
| `deidentify` | Removal of identifying information from screened utterances |
| `annotation` | Export of the clinical annotation workbook |

Alternatively, execute the entire data preparation pipeline:

```bash
make prepare
```

The exported workbook must be manually annotated before supervised model evaluation.

### Phase 2 — NLP Model Evaluation

```bash
make scores
make e0
```

- `scores`: Extract model prediction scores and rankings.
- `e0`: Evaluate the baseline experiment.

Evaluate experiment-specific predictions with:

```bash
make evaluate EXPERIMENT=E1 SCORES=/path/to/e1_predictions.csv
```

Experiment results are consolidated into a shared evaluation workbook.

Threshold calibration and model selection must use development data only. Final test data must remain independent of model and threshold selection.

Regenerate predictions or scores when required by changes to the classification configuration.

### Phase 3 — Multimodal Feature Engineering

```bash
make profiles
make dataset
```

- `profiles`: Construct session-level therapist intervention profiles from the selected classification output.
- `dataset`: Integrate patient acoustic features, therapist profiles and clinical outcomes into longitudinal modeling datasets.

### Phase 4 — Longitudinal Modeling

The resulting datasets support the investigation of:

- Within-session therapist adaptation.
- Between-session vocal state transitions.
- Longitudinal therapist–patient interaction patterns.
- Clinical outcome prediction.

## Acoustic Representations

Speaker diarization is performed using a manually annotated patient speech interval as a reference for speaker identification across sessions.

Patient and therapist speech are extracted from exclusive diarization turns and processed using five-second segments.

The acoustic representations include:

| Feature | Description |
|---|---|
| F0 | Fundamental frequency statistics |
| RMS | Speech energy |
| LogMel | Time-frequency spectral representation |

Each LogMel segment is stored as a NumPy array with shape `[time, mel_bins]`.

Combining segments from a given speaker and session produces a representation with shape `[segments, time, mel_bins]`, suitable for CNN-based encoding.

## Data Privacy and Reproducibility

Clinical audio, identifiable transcripts, annotation workbooks, credentials, and patient-level experimental outputs must remain outside the public repository.
