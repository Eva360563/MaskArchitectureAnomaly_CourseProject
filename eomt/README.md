# Encoder-only Mask Transformer (EoMT)

This directory contains the [EoMT implementation](https://github.com/tue-mps/eomt) from the Mobile Perception Systems Lab at TU/e, distributed under the [MIT licence](LICENSE). For the course experiments, see the [Colab guide](../docs/experiments.md#colab-setup), [fine-tuning notebook](../notebooks/02_eomt_fine_tuning.ipynb) and [anomaly evaluation](../notebooks/04_eomt_anomaly.ipynb).

## Local setup

The commands below use the bundled Lightning CLI. From the repository root, create a separate environment for EoMT.

```bash
cd eomt
conda create -n eomt python=3.12
conda activate eomt
python -m pip install -r requirements.txt
```

The training configuration uses [Weights & Biases](https://wandb.ai/) for experiment logging. Run `wandb login` to connect your account or set `export WANDB_MODE=offline` to log locally.

## Cityscapes training

Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip` from [Cityscapes](https://www.cityscapes-dataset.com/). Place both archives in the same directory and pass that directory as `--data.path`. The loader reads the archives directly.

The [Cityscapes configuration](configs/dinov2/cityscapes/semantic/eomt_base_640.yaml) uses a DINOv2 ViT-B backbone. The [data module](datasets/cityscapes_semantic.py) defaults to 1024 × 1024 inputs. This example uses four GPUs and four images per GPU. The [course notebook](../notebooks/02_eomt_fine_tuning.ipynb) uses a separate two-stage training loop.

```bash
python main.py fit \
  -c configs/dinov2/cityscapes/semantic/eomt_base_640.yaml \
  --trainer.devices 4 \
  --data.batch_size 4 \
  --data.path /path/to/cityscapes
```

To initialise from a compatible checkpoint with a different class vocabulary, append `--model.ckpt_path /path/to/pytorch_model.bin --model.load_ckpt_class_head False` to skip loading the classification head.

## Semantic validation

Use a matching [Cityscapes checkpoint](https://drive.google.com/drive/folders/1q2vHUzora2nP52fP50zmoQAykWuwoGav?usp=drive_link) for validation. Access to the course folder may require permission.

```bash
python main.py validate \
  -c configs/dinov2/cityscapes/semantic/eomt_base_640.yaml \
  --model.network.masked_attn_enabled False \
  --trainer.devices 4 \
  --data.batch_size 4 \
  --data.path /path/to/cityscapes \
  --model.ckpt_path /path/to/eomt_cityscapes.bin
```

The repository also includes a [COCO panoptic configuration](configs/dinov2/coco/panoptic/eomt_base_640_2x.yaml) and the [upstream inference notebook](inference.ipynb) for visualising predictions with pretrained models.
