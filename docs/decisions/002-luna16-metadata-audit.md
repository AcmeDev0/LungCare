# Decision 002: Isolated LUNA16 metadata-audit scaffold

**Status:** Accepted for Phase 1 metadata validation; no LUNA16 data has been
downloaded or inspected in this repository.

## Decision

Create a standard-library-only research namespace under `src/luna16/` and
dedicated tests under `tests/luna16/`. The first executable tool validates a
user-supplied `candidates_V2.csv`, joins rows to scans by `seriesuid`, inspects
MetaImage geometry and raw-file size metadata, and writes manifests to an
explicit output directory outside the dataset tree.

Keep the existing IQ-OTH/NCCD workflow at its current paths. Clarify that the
root `AGENTS.md` governs that legacy workflow while the LUNA16-specific
instructions and research documents govern the new namespace.

## Rationale

The project has no approved LUNA16 data in the repository, and the user plans
to download and inspect the dataset in Colab. A local metadata tool therefore
accepts paths at runtime, performs no download, and avoids adding dependencies.
Synthetic non-identity geometry tests can verify coordinate mathematics before
any real volume is used.

The scanner metadata audit does not establish world-coordinate convention,
axis order, intensity scaling, or HU semantics. It records those limitations
and does not read voxel arrays. A metadata join with no out-of-bounds candidates
is not sufficient approval for patch extraction.

## Alternatives rejected

- **Move or rename legacy 2D files:** risks breaking existing paths and API
  behavior; no such move is needed to establish a separate research namespace.
- **Reuse the legacy model, transforms, or splits:** they do not represent 3D
  volumes, physical coordinates, or official scan-grouped folds.
- **Download, extract, or install dependencies in this phase:** the user
  specified Colab for dataset acquisition and inspection; this scaffold does
  not need those actions.
- **Interpret candidate coordinates as array indices or assume HU:** both
  would bypass unverified source geometry and scaling conventions.

## Validation and guardrails

- Test the full affine world/index mapping using non-identity origin, spacing,
  and direction.
- Reject invalid binary labels, unknown scan IDs, duplicate candidate rows,
  missing official subset directories, unsupported headers, and raw-size
  mismatches visibly.
- Preserve candidate source-row identity and official subset membership.
- Retain out-of-bounds candidates in the manifest and mark the report for
  review rather than silently excluding them.
- Do not read, overwrite, or store source volumes in the repository.

## Run in Colab or local Python 3.11

From the repository root, place `src` on `PYTHONPATH` and provide the actual
dataset, candidate CSV, and output paths. Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
py -3.11 -m luna16.audit `
  --data-root "D:\data\LUNA16" `
  --candidate-csv "D:\data\candidates_V2.csv" `
  --output-dir "D:\research-output\luna16-audit"
```

Colab:

```bash
PYTHONPATH=src python -m luna16.audit \
  --data-root /content/LUNA16 \
  --candidate-csv /content/candidates_V2.csv \
  --output-dir /content/drive/MyDrive/luna16-audit
```

Outputs are `candidate_manifest.csv`, `scan_manifest.csv`, and
`audit_report.json`. The report includes candidate and manifest checksums but
explicitly notes that raw volume checksums were not computed. No dataset is
bundled with the repository.
