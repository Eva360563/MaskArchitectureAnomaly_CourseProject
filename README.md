# Road anomaly segmentation with ERFNet and EoMT

Can a model trained to label roads, cars and pedestrians also spot unfamiliar objects? This PyTorch course project compares a convolutional network (ERFNet) and a vision transformer (EoMT) across five road anomaly datasets. It tests how model confidence, mask predictions and fine-tuning affect pixel-level anomaly detection.

[View the experiments](notebooks/) · [Compare all 75 results](docs/anomaly-results.csv) · [Run the models](docs/experiments.md)

![A Cityscapes street scene with a cyclist on the right, the EoMT semantic prediction and the ground-truth labels.](docs/cityscapes-example.png)

*Cityscapes validation image 50 from the [segmentation notebook](notebooks/01_cityscapes_segmentation.ipynb). The panels use independent colour scales. Compare the outlines of the cyclist, cars and road.*

## How fine-tuning affected anomaly detection

The fine-tuned EoMT model led on three of five datasets. Its largest advantage over the original Cityscapes checkpoint was **28.50 percentage points** on Fishyscapes Static. On RoadAnomaly, the original checkpoint led by 4.87 points.

The table uses the same anomaly score throughout, one minus the maximum softmax probability (MSP). Each value is pixel-level average precision in percent. Higher is better.

| Validation set | ERFNet | EoMT · COCO | EoMT · Cityscapes | EoMT · COCO fine-tuned on Cityscapes |
|---|---:|---:|---:|---:|
| SMIYC RoadAnomaly21 | 29.08 | 34.44 | **74.37** | 68.61 |
| SMIYC RoadObstacle21 | 2.71 | 1.40 | 90.11 | **92.03** |
| Fishyscapes Lost & Found | 1.75 | 1.44 | 25.42 | **32.21** |
| Fishyscapes Static | 7.47 | 6.19 | 54.35 | **82.85** |
| RoadAnomaly | 12.42 | 20.75 | **75.68** | 70.81 |

These are saved course validation results. The notebooks pool pixels from images containing labelled anomalies and use different input resolutions across models. The [evaluation guide](docs/experiments.md#reading-the-results) explains the protocol, scoring methods and false-positive rates.

## Experiments

| Notebook | What to look for |
|---|---|
| [01 · Cityscapes segmentation](notebooks/01_cityscapes_segmentation.ipynb) | Compare semantic and panoptic predictions, map COCO classes to Cityscapes and measure intersection over union. |
| [02 · Fine-tuning EoMT](notebooks/02_eomt_fine_tuning.ipynb) | Transfer COCO weights to a Cityscapes model, freeze the DINOv2 backbone, then unfreeze the last three blocks and final normalisation. |
| [03 · ERFNet baseline](notebooks/03_erfnet_anomaly.ipynb) | Inspect the validation masks and compare MSP, maximum logit and entropy on five datasets. |
| [04 · EoMT anomaly scores](notebooks/04_eomt_anomaly.ipynb) | Compare three checkpoints, add a mask-based score and test seven softmax temperatures. |

On Cityscapes, unfreezing the last three backbone blocks and final normalisation raised mean intersection over union (mIoU) from **72.87% to 75.74%**. The original Cityscapes checkpoint scored 80.72% on the same 125 images. The evaluation loop takes the first image from each batch of four. See [training and validation details](docs/experiments.md#fine-tuning-and-validation) for the separate full-set run.

## Try ERFNet on one image

Use your own road photo and the [included checkpoint](trained_models/erfnet_pretrained.pth). This example runs on CPU without a dataset or ground-truth mask. From the repository root with Python 3.12 on Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r eval/requirements.txt
python eval/erfnet_anomaly.py --cpu --method msp --preview road.jpg --output scores.png
```

Replace `road.jpg` with your image path. Brighter regions in `scores.png` indicate higher uncertainty within that image. Object boundaries can also produce high scores. The map alone cannot establish that an object is hazardous.

For the labelled datasets and GPU notebooks, see the [setup guide](docs/experiments.md).

## Credits

The experiments build on [ERFNet](https://github.com/Eromera/erfnet_pytorch) by Eduardo Romera and colleagues and the [Encoder-only Mask Transformer (EoMT)](https://github.com/tue-mps/eomt) from the Mobile Perception Systems Lab at TU/e. The bundled EoMT code retains its [MIT licence](eomt/LICENSE). The example image and annotations come from [Cityscapes](https://www.cityscapes-dataset.com/). [Course materials and data sources](docs/experiments.md#sources)
