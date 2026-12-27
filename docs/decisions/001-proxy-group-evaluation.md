# Decision 001: Exploratory proxy-group evaluation

**Status:** Accepted for pipeline construction; proxy grouping is not a patient
identifier and does not establish leakage-free evaluation.

## Decision

Provide a two-stage workflow:

1. Generate candidate proxy groups from adjacent filename indices, matching
   original dimensions, and cosine similarity of mean-centered 32x32 grayscale
   pixel embeddings.
2. Run group-disjoint cross-validation only with an explicit command-line
   acknowledgement that the groups are heuristic. Report results as exploratory
   proxy-group performance, never as patient-level performance.

The evaluation uses all 1,054 images in `data_final/ct`; therefore it consumes
the former image-level test partition and supersedes that partition as an
untouched test set for this experiment.

## Rationale

The available manifest has no patient/study identifiers. Filename order and
appearance similarity may help expose sensitivity to correlated images, but
they cannot prove that scans belong to the same person. The simple image
embedding avoids a new model-weight download and makes the grouping recipe
inspectable. Requiring similar appearance, matching dimensions, and nearby
indices is intentionally conservative, but it may split one scan across groups
or merge unrelated slices.

Each group manifest is explicitly marked `heuristic_not_patient_id`. Fold
metrics are invalid as evidence of patient-independent generalisation, even if
the computed folds are group-disjoint.

## Alternatives rejected

- **Treat filenames as patient IDs:** unsupported by the available source
  metadata and risks false identity assignments.
- **Evaluate the existing v2 checkpoint on proxy-held-out images:** invalid
  because the checkpoint was trained using the existing image-level split and
  may have seen images from those proxy groups.
- **Use the proxy result as the requested patient-level result:** scientifically
  unjustified without verified patient/study grouping.
- **Download a separate pretrained embedding model automatically:** adds an
  unapproved download and makes the grouping less transparent.

## Reproducibility and guardrails

- Store the group manifest, grouping parameters, and dataset-relative paths.
- Inspect the generated candidate-link CSV and group-size summary before CV.
- Use group-aware outer folds and group-aware validation partitions.
- Fit early stopping and temperature scaling on validation groups only.
- Record seed, git hash, group manifest hash, fold assignments, and metrics.
- Require group-review and non-patient-level CLI acknowledgements; label every
  output non-patient-level.
- Do not report metrics as clinical or validated performance.

## Run from the repository root

Windows PowerShell:

```powershell
py scripts/dataset/build_proxy_groups.py
```

Colab cell (after the repo and data are available in the runtime):

```python
!python scripts/dataset/build_proxy_groups.py
```

The dataset is git-ignored; it will not arrive with a repository clone. Make
only an authorized, de-identified dataset copy available at `data_final/ct` in
the runtime. Do not upload identifiable clinical images or commit image data.

Review `splits/proxy_groups.csv`, `splits/proxy_group_edges.csv`, and
`splits/proxy_groups_summary.json` before training. The runtime needs the
repository's NumPy, Pillow, scikit-learn, PyTorch, and torchvision dependencies;
do not install the full API requirements just for this experiment. On a CUDA
Colab runtime, the training command must explicitly opt in to downloading the
ImageNet EfficientNet-B4 weights:

```python
!python scripts/evaluation/run_proxy_group_cv.py --allow-pretrained-download --acknowledge-proxy-not-patient-level --confirm-proxy-groups-reviewed
```

The pretrained weights are a large external download. Do not use
`models/checkpoints/lungcare_ct_v2_best.pth` to initialize folds because it was
trained on the image-level partition being re-evaluated. For a cached, verified
ImageNet-only state dictionary, pass `--pretrained-state-dict PATH` instead.
