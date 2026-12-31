# Ship Detection with Mirror Ring Convolution and Roofline Analysis

An academic remote-sensing research prototype comparing standard convolution with Mirror Ring Convolution (MRC) for small-boat detection in satellite images. The project explores the accuracy and computational trade-offs relevant to edge computing.

**Status:** Preliminary notebook experiment. A two-epoch, single-seed GPU smoke test is recorded in the supplied notebook. The full 50-epoch experiment and actual edge-device deployment are not yet verified.

## Architecture

```mermaid
flowchart TD
    A[Remote-sensing image] --> B[512 x 512 letterbox and normalization]
    B --> C[Pretrained ResNet-18 feature extractor]
    C --> D[Feature pyramid fusion at stride 4]
    D --> E{Detector variant}
    E --> F[Standard residual 3 x 3 convolution]
    E --> G[Mirror Ring Convolution H and W]
    F --> H[CenterNet-style heatmap and box regression head]
    G --> H
    H --> I[Bounding boxes and confidence scores]
    I --> J[Boat count and port activity proxy]
    H --> K[Roofline estimates and GPU latency]
```

## Dataset

The provided `dataset_1.zip` was inspected locally: 621 PNG images and 621 matching Pascal VOC-style XML annotations, containing 1,951 boxes labeled `boat`. There are no missing image references or degenerate coordinate boxes in the inspected archive. ZIP integrity passed.

| Split (fixed split seed 0) | Images | Annotated boats |
|---|---:|---:|
| Train | 434 | 1,221 |
| Validation | 93 | 504 |
| Test | 94 | 226 |
| Total | 621 | 1,951 |

Expected archive structure:

```
dataset_1.zip
├── annotations/
│   ├── boat0.xml
│   └── ...
└── images/
    ├── boat0.png
    └── ...
```

The dataset is **not included**: the archive is approximately 123 MiB, and no redistribution license or source attribution was supplied. Obtain authorized access from the dataset owner or project team. Before making this repository public, confirm data provenance, source-paper citations and the team's authorization to share the code and results. No open-source license is asserted here.

## Run the notebook (recommended: Google Colab)

1. Open `FTD_Colab_Detector.ipynb` in Google Colab.
2. Choose Runtime → Change runtime type → GPU (e.g. T4).
3. In the Colab Files sidebar, upload your authorized `dataset_1.zip` to `/content/dataset_1.zip`. This avoids the notebook's interactive upload branch.
4. Leave `QUICK = True` in the CONFIG cell and run all cells.
5. After the smoke test succeeds, set `QUICK = False` and run all cells for the configured 50 epochs per variant and two seeds (0, 1).

The original run recorded PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130 and a Tesla T4. Colab ordinarily provides its own GPU-compatible PyTorch build. The `requirements.txt` file lists the core imported third-party packages; it is not a locked environment or an installation command for CUDA.

For a local archive integrity check, no third-party packages are required:

```bash
python validate_dataset.py path/to/dataset_1.zip
```

The notebook is Colab-specific (CUDA, /content paths and Colab upload/download helpers). Local Windows training would need additional adaptation.

## Preliminary results

Recorded test-set metrics from the existing notebook (2 epochs, seed 0; threshold chosen on the validation set). These are not final accuracy results, nor a statistically robust comparison.

| Metric | Standard | MRC |
|---|---:|---:|
| Trainable parameters (reported total) | 2,922,757 | 2,918,661 |
| AP50 (IoU ≥ 0.50) | 0.038 | 0.087 |
| Precision | 0.091 | 0.122 |
| Recall | 0.199 | 0.288 |
| F1 | 0.125 | 0.172 |
| Centre-hit F1 | 0.336 | 0.460 |
| Count MAE | 4.968 | 3.755 |
| Recorded T4 FP32 latency, batch 1 (ms) | 9.24 | 9.19 |
| Recorded T4 FP16 autocast latency, batch 1 (ms) | 3.57 | 3.95 |

MRC had higher AP50 in this particular smoke test; both variants have low AP50 after two epochs. MRC was slower under FP16 autocast in the recorded T4 measurement. The results do not establish superiority or deployment readiness.

The notebook also includes a first-order theoretical roofline estimate (convolution/MRC layers only, idealized memory traffic), a count-based port activity proxy (ships per megapixel when GSD is unknown) and weight-only simulated INT8 quantization. It does not demonstrate measured Jetson performance, real INT8 inference or deployment.

## Repository contents

- `FTD_Colab_Detector.ipynb` — training, evaluation and profiling notebook.
- `requirements.txt` — core third-party packages.
- `validate_dataset.py` — offline ZIP and annotation integrity checker.
- `results_quick.csv` — transcribed preliminary metrics.
- `.gitignore` — excludes local datasets, generated outputs, checkpoints and environment files.

Notebook source code is preserved from the supplied file; the introductory markdown was updated and cell outputs were cleared for sharing. GPU training was not rerun during packaging. The supplied training logs show mixed-precision scheduler and deprecated GradScaler warnings that should be addressed before the full experiment. The augmentation RNG is not fully controlled by the configured training seed.

## Next steps

- Confirm the original dataset and MRC paper citations and sharing permissions.
- Fix training warnings and control augmentation randomness.
- Run the full 50-epoch comparison across seeds, report uncertainty and examine detection errors.
- Benchmark on actual edge hardware; evaluate real quantization separately.
- After training, build an inference API (FastAPI) and a simple image-upload demo.
