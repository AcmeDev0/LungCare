# Decision 003: Colab download and partial LUNA16 inspection

**Status:** Implemented for the requested download/inspection setup. Real-data
execution and scientific review remain pending.

## Decision

Provide `notebooks/luna16_download_inspect.ipynb` as a self-contained CPU Colab
notebook. Default to official subset0 plus the complete candidates_V2 table and
reference annotations. Resolve downloads from fixed Zenodo records 3723295 and
4121926; record source metadata, file sizes, checksums, and installed versions.

Use resumable downloads, checksum verification, CRC-checked extraction, and
disk-space checks. Keep archives and volumes outside Git. Export small research
reports to Drive; local Colab storage remains ephemeral by default.

Inspect physical geometry with SimpleITK and an explicit affine calculation,
including a synthetic non-identity transform/array-axis check. Preserve original
candidate row numbers and official scan/subset assignments. Retain uninspected
candidates separately and flag out-of-bounds rows without dropping or clipping
them. Save example three-plane views using stored-value display percentiles.

## Rationale and alternatives

- A single subset limits initial storage and transfer costs. Downloading all ten
  first is unnecessary for learning the format and can exceed free storage.
- The existing repository auditor requires all ten subsets. Do not weaken that
  contract to make a partial inspection appear complete.
- The new audit namespace is currently untracked. A GitHub clone would not
  reliably supply it, so this notebook contains its own inspection helpers.
  Consolidation into the research package is deferred until a committed version
  and the real-data requirements are established.
- Do not reuse the legacy 2D transforms, metrics, checkpoints, or API.
- CPU inspection avoids consuming GPU quota. SimpleITK plus Colab's existing
  scientific stack is sufficient; no training dependencies are installed here.

## Evidence and limits

Sources checked 2026-12-15:

- https://luna16.grand-challenge.org/Data/
- https://zenodo.org/records/3723295
- https://zenodo.org/records/4121926
- https://simpleitk.org/SimpleITK-Notebooks/01_Image_Basics.html

The official data description specifies candidates_V2 and physical coordinates.
The Zenodo distribution lists CC BY 4.0 and the upstream LIDC/IDRI attribution.
The notebook saves the source records instead of assuming dataset counts.

Coordinate round-trip agreement and plausible stored values do not establish
HU semantics or anatomical LPS/RAS convention. Those remain explicit review
items. Example views do not validate every scan or candidate. This notebook
does not extract training patches, create inner splits, fit models, or establish
full-dataset readiness from a partial download.

## Validation

Use standard-library tests to compile notebook code cells and exercise download
resume/integrity and extraction traversal/CRC safeguards with synthetic inputs.
The in-notebook SimpleITK smoke test executes in Colab. Real Zenodo transfers,
Google Drive authorization, and volume inspection require the user's Colab run;
synthetic tests must not be reported as a successful real-data audit.
