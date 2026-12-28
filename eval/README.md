# ERFNet evaluation

[Try one image on CPU](../README.md#try-erfnet-on-one-image) · [Evaluate labelled images](../docs/experiments.md#erfnet-evaluation) · [View the notebook](../notebooks/03_erfnet_anomaly.ipynb)

[erfnet_anomaly.py](erfnet_anomaly.py) implements the three anomaly scores from notebook 03. After installing the [dependencies](requirements.txt), run the following command from the repository root. Replace the input pattern with the path to your validation images.

```bash
python eval/erfnet_anomaly.py --method msp --input 'Validation_Dataset/RoadAnomaly21/images/*.png'
```

Set `--method` to `msp`, `maxlogit` or `maxentropy`. The runner loads the [bundled ERFNet weights](../trained_models/erfnet_pretrained.pth) and uses CUDA when available. Add `--cpu` to run on CPU. The output shows average precision and the false-positive rate at 95% recall.

The [experiment guide](../docs/experiments.md#reading-the-results) explains the mask layout, the evaluation protocol and the [data sources](../docs/experiments.md#sources). For the EoMT comparison, see [notebook 04](../notebooks/04_eomt_anomaly.ipynb).

## Original utilities

The course starter includes [evalAnomaly.py](evalAnomaly.py), which predates the notebook’s `--method` option. The following scripts also come from the original ERFNet setup. They may require older PyTorch versions, CUDA or optional packages such as Visdom.

| Script | Purpose |
|---|---|
| [eval_cityscapes_color.py](eval_cityscapes_color.py) | Save colour-coded segmentation predictions. |
| [eval_cityscapes_server.py](eval_cityscapes_server.py) | Convert predictions to the original Cityscapes label IDs for submission. |
| [eval_iou.py](eval_iou.py) | Calculate mean and per-class intersection over union on a labelled split. |
| [eval_forwardTime.py](eval_forwardTime.py) | Time forward passes for a specified image width and height. |

Run these utilities from `eval/` and use `--help` for script-specific arguments. The Cityscapes scripts accept `--datadir /path/to/cityscapes/ --subset val`. For train IDs, use the [Cityscapes conversion script](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/preparation/createTrainIdLabelImgs.py) on the fine annotations.
