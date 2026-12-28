# Road scene experiments

[Overview](../README.md) · [Results CSV](anomaly-results.csv) · [Notebooks](../notebooks/) · [Data and credits](#sources)

## Choose a starting point

- To see the output on your own image, use the [CPU example](../README.md#try-erfnet-on-one-image). It uses the full ERFNet checkpoint included in this repository. No sign-in or labels are needed.
- To compute metrics on labelled data, follow [ERFNet evaluation](#erfnet-evaluation).
- To inspect the course runs, open the rendered notebooks. To rerun them, use [Colab setup](#colab-setup) and supply the datasets and EoMT weights.

## Reading the results

The [CSV](anomaly-results.csv) collects the saved outputs of [notebook 03](../notebooks/03_erfnet_anomaly.ipynb) and [notebook 04](../notebooks/04_eomt_anomaly.ipynb) before temperature scaling. Each of five validation sets has three ERFNet scores and four scores for each of three EoMT checkpoints.

| Method | How a pixel gets a high anomaly score |
|---|---|
| `msp` | The largest softmax probability is low. The score is one minus that probability. |
| `maxlogit` | The largest per-class output is low. The notebook subtracts that maximum from one. |
| `maxentropy` | The softmax distribution spreads its probability across multiple classes. |
| `rba` | No query has both a strong mask response and a confident foreground class. The EoMT implementation subtracts the largest product of those two values from one. |

The notebooks call scikit-learn’s `average_precision_score` and print the result as AuPRC. **Average precision (AP)** rewards ranking anomaly pixels above background pixels. **FPR95** is the percentage of background pixels flagged at 95% true positive rate. Higher AP and lower FPR95 are better.

Both evaluators pool pixels across images containing at least one labelled anomaly. They use 0 for background and 1 for anomaly, ignore other values and convert label 2 to 1 for RoadAnomaly. Images without any anomaly pixels do not contribute false positives. Interpret these scores within that sampling protocol.

| Model in the CSV | Initialisation and task | Anomaly input (height × width) |
|---|---|---:|
| ERFNet | Cityscapes semantic segmentation, supplied full checkpoint | 512 × 1024 |
| EoMT-COCO | COCO panoptic checkpoint with 133 classes | 640 × 640 |
| EoMT-CS | Cityscapes semantic checkpoint with 19 classes | 1024 × 1024 |
| EoMT-Finetuned | COCO weights adapted to Cityscapes in two stages | 1024 × 1024 |

The anomaly experiment uses the semantic scoring path for all EoMT models, including COCO. The separate Cityscapes visualisation uses panoptic decoding for COCO. Differences in pretraining, resolution and class vocabulary all affect the comparison.

**Temperature scaling.** Notebook 04 also evaluates seven temperatures on cached EoMT-CS outputs. The mean MSP average precision across the five sets rose from 63.98% at T = 1 to 64.14% at T = 3.5. The notebook chose and evaluated the temperature on the same validation sets.

## ERFNet evaluation

Follow the [installation steps](../README.md#try-erfnet-on-one-image) first. Extract the course validation archive and point the command at a single dataset. Each image needs a PNG mask with the same stem in the sibling `labels_masks/` folder. Quote the glob so Python receives the entire pattern.

```bash
python eval/erfnet_anomaly.py --cpu --method maxlogit --input 'Validation_Dataset/RoadAnomaly21/images/*.png'
```

The [runner](../eval/erfnet_anomaly.py) uses the scoring code from the original ERFNet notebook. It uses CUDA when available unless you pass `--cpu`. For a single unlabelled image, `--preview` saves a heatmap with a colour scale fitted to that image. Its brightness is relative within the image.

| CSV ID | Folder under `Validation_Dataset/` | Image pattern |
|---|---|---|
| `SMIYC_RA21` | `RoadAnomaly21` | `images/*.png` |
| `SMIYC_RO21` | `RoadObsticle21` | `images/*.webp` |
| `FS_LaF` | `FS_LostFound_full` | `images/*.png` |
| `FS_Static` | `fs_static` | `images/*.jpg` |
| `RoadAnomaly` | `RoadAnomaly` | `images/*.jpg` |

The spelling `RoadObsticle21` matches the course archive. Keep it when using the notebook paths.

## Colab setup

Use a fresh GPU runtime for each notebook. The first cells clone this repository into `/content/MaskArchitectureAnomaly_CourseProject`, install the relevant [ERFNet](../eval/requirements.txt) or [EoMT](../eomt/requirements.txt) dependencies and mount Google Drive. If Colab requests a restart after installation, restart before importing the models and resume from the Drive mount. The EoMT backbone may download pretrained weights through `timm` on first use.

The saved paths assume the layout below. To use different names or folders, update the path variables and archive extraction cells. Keep the two Cityscapes archives zipped. Only the anomaly archive is extracted.

```text
MyDrive/
├── Trained_Datasets/
│   ├── leftImg8bit_trainvaltest.zip
│   ├── gtFine_trainvaltest.zip
│   ├── Copia di eomt_cityscapes.bin
│   ├── Copia di eomt_coco.bin
│   └── Copia di Anomaly_Validation_Datasets.zip
├── eomt_finetuned_v2_phase1.bin
└── eomt_finetuned_v2.bin
```

1. [Cityscapes segmentation](../notebooks/01_cityscapes_segmentation.ipynb) needs the Cityscapes archives and both pretrained EoMT checkpoints.
2. [Fine-tuning](../notebooks/02_eomt_fine_tuning.ipynb) uses the same inputs and **writes checkpoints to Drive**. Change `SAVE_PATH` before training if you have existing runs. The notebook also saves one checkpoint per epoch during phase two. To evaluate existing weights, skip training and set the checkpoint paths in the setup cell.
3. [ERFNet evaluation](../notebooks/03_erfnet_anomaly.ipynb) runs independently with the anomaly archive and bundled ERFNet weights.
4. [EoMT evaluation](../notebooks/04_eomt_anomaly.ipynb) needs the anomaly archive, Cityscapes archives for the data loader, both pretrained EoMT checkpoints and the final fine-tuned checkpoint. The optional temperature sweep caches large tensors under `MyDrive/saved_logits/`.

The repository includes [ERFNet weights](../trained_models/). The EoMT checkpoints and full datasets are external. The [Cityscapes](../eomt/configs/dinov2/cityscapes/semantic/eomt_base_640.yaml) and [COCO](../eomt/configs/dinov2/coco/panoptic/eomt_base_640_2x.yaml) configurations both use a DINOv2 ViT-B backbone.

## Fine-tuning and validation

Notebook 02 loads the COCO weights that match the Cityscapes architecture, skipping five incompatible entries. It trains with AdamW, cosine learning-rate decay and mixed precision.

| Phase | Trainable parameters | Epochs | Initial learning rate | Subset mIoU |
|---|---:|---:|---:|---:|
| Frozen backbone | 6,600,980 | 20 | 0.0001 | 72.87% |
| Also train blocks 9–11 and backbone normalisation | 27,870,740 | 20 | 0.00001 | 75.74% |

The fine-tuning validation loop takes only the first image in each batch of four. That covers 125 of the 500 validation images. In the same subset comparison, the original Cityscapes checkpoint scored 80.72% mean intersection over union (mIoU).

Notebook 01 uses batches of one and reports **81.68% mIoU** across all 500 Cityscapes images. Its COCO comparison reports 45.92% after mapping labels and ignoring unmapped predictions. The historical summary cell in notebook 02 prints a fixed COCO value of 25.11%. Use the computed outputs in notebook 01 for that experiment.

## Sources

- Course briefs from the starter repository — [mask architecture anomaly segmentation](https://drive.google.com/file/d/1Vz08DHsP_mojpCTAQTR6NHVq-2rEqAZM/view?usp=sharing) and [comprehensive road scene understanding](https://drive.google.com/file/d/1tq5F_j_8O2vlGWbkU1ayPjYvCml1VEwr/view?usp=sharing).
- [Cityscapes](https://www.cityscapes-dataset.com/) provides the street scenes and labels. Follow the provider’s terms for access and use.
- Course links for [anomaly validation data](https://drive.google.com/file/d/1zcayoIIJztxKuHOIjmSjGoQBDy4RdETr/view?usp=drive_link), [additional evaluation images](https://drive.google.com/file/d/1r2eFANvSlcUjxcerjC8l6dRa0slowMpx/view) and the [Cityscapes checkpoint folder](https://drive.google.com/drive/folders/1q2vHUzora2nP52fP50zmoQAykWuwoGav?usp=drive_link) may require permission. Use a matching COCO panoptic checkpoint from the course or [upstream EoMT project](https://github.com/tue-mps/eomt).
- The original Colab notebooks referenced [Eva360563’s course repository](https://github.com/Eva360563/MaskArchitectureAnomaly_CourseProject). The reorganised notebooks link to this checkout’s GitHub project.
