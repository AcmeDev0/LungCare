# Literature Review

**Status:** Focused planning review. The references below were checked against the official LUNA16 pages, publisher/proceedings pages, or bibliographic records. No performance number from a paper is a target for this project.

## Literature themes and verified evidence

### LUNA16 task and labels

The official LUNA16 data page defines a false-positive-reduction track in which provided candidate locations are classified. It specifies `candidates_V2.csv` as the extended candidate set, advises against using the older `candidates.csv`, describes ten official subsets for ten-fold cross-validation, and states that candidate coordinates are physical/world coordinates. The page defines label `1` as nodule and `0` as non-nodule. Its detection reference standard includes nodules at least 3 mm accepted by at least three of four radiologists; it also notes that multiple candidates may correspond to a nodule. These are imaging-reference labels, not pathology-confirmed cancer. [Verified primary source: LUNA16 Data](https://luna16.grand-challenge.org/Data/).

The official LUNA16 evaluation is a detection-oriented FROC procedure, with sensitivity assessed against false positives per scan and scan-level bootstrapping. It is not interchangeable with a generic binary candidate-classification AUROC or AUPRC. [Verified primary source: LUNA16 Evaluation](https://luna16.grand-challenge.org/Evaluation/).

### Candidate false-positive reduction

Setio et al. describe a candidate-based false-positive-reduction approach using differently oriented 2D views and convolutional networks on candidates from multiple detection algorithms. The LUNA16 challenge paper compares detection and false-positive-reduction systems and distinguishes the candidate-classification track from building a complete detector. These works establish that candidate classification and proposal generation are separate tasks; they do not validate the proposed models or establish results for this project. [Setio et al., 2016, PubMed record](https://pubmed.ncbi.nlm.nih.gov/26955024/); [Setio et al., 2017, LUNA16 challenge paper](https://doi.org/10.1016/j.media.2017.06.015).

Prior work directly challenges a broad novelty claim: Zuo et al. report a multi-branch 3D CNN for LUNA16 candidate classification and false-positive reduction, and Qu et al. report a multi-path 3D CNN on LUNA16. Their published metrics (including classification measures and CPM/FROC-related results) are paper-reported results, not LungCare results. Before quantitative comparison, verify each paper's candidate release/version, fold construction, candidate-to-scan handling, preprocessing, and metric protocol against this proposed study. A 3D CNN applied to LUNA16 candidates is therefore not, by itself, a novel contribution. [Zuo et al., 2020, DOI 10.1007/s10278-020-00326-0](https://doi.org/10.1007/s10278-020-00326-0); [Qu et al., 2021, DOI 10.1007/s11548-021-02478-y](https://doi.org/10.1007/s11548-021-02478-y).

### Architecture and resource efficiency

Residual connections are a well-established deep-network design and provide a defensible baseline family; the original ResNet paper is not evidence that a 3D ResNet-18 will perform well on LUNA16 candidate labels. [He et al., 2016, CVPR open-access paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).

Factorized/separated 3D convolution has been studied as a way to reduce volumetric-kernel cost in medical image analysis. This is general architecture precedent, not evidence that the planned depthwise-separable candidate classifier is novel or more efficient. Whether it saves memory or time for these patch dimensions and hardware, and what discrimination/calibration trade-off it causes, remains an empirical question. [Qu, Wu, and Zou, 2020, DOI 10.3390/app10020485](https://doi.org/10.3390/app10020485).

### Calibration and selective prediction

Temperature scaling is a post-hoc calibration method described by Guo et al. It should be fitted on development/validation data only; calibration quality must be measured on held-out outer folds and reported with sample-size limitations. [Guo et al., 2017, PMLR](https://proceedings.mlr.press/v70/guo17a.html).

Selective classification formalizes a reject/abstain option by trading coverage against risk. This provides a methodological basis for reporting coverage-risk curves, but does not itself guarantee reliable behavior on this dataset or make an abstention clinically actionable. [Geifman and El-Yaniv, 2017, NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

### Explainability

Grad-CAM produces coarse class-discriminative localization maps from gradients and convolutional feature maps. It is an explanation visualization, not a validated localization measure or proof of reasoning. With candidate point labels and no nodule masks, this study cannot report segmentation overlap. [Selvaraju et al., 2017, ICCV open access](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).

## Research gaps to investigate (hypotheses, not established facts)

1. Under a fixed LUNA16 `candidates_V2.csv` protocol, how do 3D ResNet-18, compact 3D CNN, and depthwise-separable 3D CNN compare in scan-held-out candidate discrimination, calibration, and compute? This architecture comparison is potentially incremental relative to published 3D LUNA16 candidate classifiers.
2. Can geometry-preserving patch extraction be specified and audited reproducibly, and do design choices such as fixed physical field of view or target spacing affect errors and compute? No geometry variant may use incorrect coordinate transforms as a comparator.
3. What candidate coverage/error trade-offs result from validation-selected abstention, and are they stable across the ten held-out subsets?
4. Are model scores robust to scan spacing and acquisition heterogeneity available in the source files, and to pre-specified small perturbations that preserve the candidate label?
5. Are explanation maps stable under model/input sanity checks and meaningfully centered on the candidate coordinate? Without segmentation masks, this is not a voxel-localization accuracy study.
6. Do parameter count, FLOPs/MACs, peak memory, throughput, and inference latency support a comparative resource-efficiency claim on a specified Colab T4/runtime configuration? The claim must be tied to measured hardware and an explicit counting/timing protocol, not inferred from parameter count alone.

## Novelty assessment and open review work

The clearly established prior art already covers LUNA16 false-positive reduction, multi-view 2D CNNs, and multiple 3D CNN variants evaluated on candidate patches. Thus, the proposed ResNet-18/compact/depthwise architecture comparison, calibration, and abstention combination should be framed as an engineering/evaluation study unless a systematic review identifies a well-supported narrower gap. Resource reporting, transparent geometry handling, strict scan grouping, and leakage-safe selection may improve reproducibility, but they are methodological contributions only if prior protocols are systematically checked and the resulting differences are explicit. This focused review does not establish priority or novelty.

Before asserting a gap, compare primary papers on the exact candidate CSV release, official-subset use, scan-level partitioning, physical-coordinate/crop procedure, class metrics versus official CPM, calibration/uncertainty, and reported compute. The repository currently has no LUNA16 data or experiment results against which prior methods can be reproduced.

## Evidence versus hypotheses

**Verified:** official LUNA16 label semantics, use of `candidates_V2.csv`, ten official subsets, physical-coordinate representation, and the distinction between its FROC evaluation and generic candidate metrics. Prior literature includes 2D multi-view and 3D candidate-classification approaches; temperature scaling, selective prediction, residual blocks, and Grad-CAM have published methodological foundations.

**Not established:** the proposed model's accuracy, calibration, uncertainty quality, compute advantage, explanation validity, robustness, or superiority to any published system. No experiment has yet been run on LUNA16 in this repository. No clinical or cancer-diagnostic claim follows from candidate classification.

## References

1. LUNA16 Challenge Organizers. [Data](https://luna16.grand-challenge.org/Data/) and [Evaluation](https://luna16.grand-challenge.org/Evaluation/). Official benchmark documentation; accessed 2026-12-14.
2. Setio A.A.A. et al. “Pulmonary Nodule Detection in CT Images: False Positive Reduction Using Multi-View Convolutional Networks.” [PubMed record](https://pubmed.ncbi.nlm.nih.gov/26955024/), 2016.
3. Setio A.A.A. et al. “Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: The LUNA16 challenge.” *Medical Image Analysis*, 2017. [DOI: 10.1016/j.media.2017.06.015](https://doi.org/10.1016/j.media.2017.06.015).
4. Zuo W., Zhou F., He Y. “An Embedded Multi-branch 3D Convolution Neural Network for False Positive Reduction in Lung Nodule Detection.” *Journal of Digital Imaging*, 2020;33:846–857. [DOI: 10.1007/s10278-020-00326-0](https://doi.org/10.1007/s10278-020-00326-0); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7522146/).
5. Yuan H., Fan Z., Wu Y., Cheng J. “An efficient multi-path 3D convolutional neural network for false-positive reduction of pulmonary nodule detection.” *International Journal of Computer Assisted Radiology and Surgery*, 2021;16:2269–2277. [DOI: 10.1007/s11548-021-02478-y](https://doi.org/10.1007/s11548-021-02478-y); [PubMed record](https://pubmed.ncbi.nlm.nih.gov/34449037/).
6. Qu L., Wu C., Zou L. “3D Dense Separated Convolution Module for Volumetric Medical Image Analysis.” *Applied Sciences*, 2020;10(2):485. [DOI: 10.3390/app10020485](https://doi.org/10.3390/app10020485).
7. He K. et al. “Deep Residual Learning for Image Recognition.” CVPR, 2016. [CVF open-access paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
8. Guo C. et al. “On Calibration of Modern Neural Networks.” ICML/PMLR 70, 2017. [PMLR paper](https://proceedings.mlr.press/v70/guo17a.html).
9. Geifman Y., El-Yaniv R. “Selective Classification for Deep Neural Networks.” NeurIPS 30, 2017. [NeurIPS paper](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
10. Selvaraju R.R. et al. “Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization.” ICCV, 2017. [CVF open-access paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).

