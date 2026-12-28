"""Run the course notebook's three ERFNet anomaly scores on CPU or CUDA."""

import argparse
import glob
import random
from pathlib import Path

import numpy as np
import torch
from ood_metrics import fpr_at_95_tpr
from PIL import Image
from sklearn.metrics import average_precision_score
from torchvision.transforms import Compose, Resize, ToTensor

from erfnet import ERFNet

WEIGHTS = Path(__file__).resolve().parents[1] / "trained_models"
SIZE = (512, 1024)
image_transform = Compose([Resize(SIZE, Image.Resampling.BILINEAR), ToTensor()])
mask_transform = Resize(SIZE, Image.Resampling.NEAREST)


def load_model(path, device):
    model = ERFNet(20)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in weights.items()}
    # The full checkpoint omits the auxiliary head used only by only_encode=True.
    missing, extra = model.load_state_dict(state, strict=False)
    auxiliary = {"encoder.output_conv.weight", "encoder.output_conv.bias"}
    if set(missing) - auxiliary or extra:
        raise ValueError(f"Incompatible checkpoint. Missing {missing}, unexpected {extra}")
    return model.eval().to(device)


def anomaly_score(logits, method):
    if method == "maxlogit":
        return 1.0 - logits.amax(dim=0)
    probs = logits.softmax(dim=0)
    if method == "msp":
        return 1.0 - probs.amax(dim=0)
    if method == "maxentropy":
        return -(probs * (probs + 1e-10).log()).sum(dim=0)
    raise ValueError(f"Unknown method {method}")


def read_mask(path):
    mask_path = path.parent.parent / "labels_masks" / path.with_suffix(".png").name
    with Image.open(mask_path) as image:
        mask = np.array(mask_transform(image))
    if path.parent.parent.name == "RoadAnomaly":
        mask[mask == 2] = 1
    return mask


@torch.inference_mode()
def predict(model, path, method, device):
    with Image.open(path) as image:
        inputs = image_transform(image.convert("RGB")).unsqueeze(0).to(device)
    return anomaly_score(model(inputs)[0], method).cpu().numpy()


def evaluate(model, paths, method, device):
    # Match the saved notebook protocol. Only pool pixels from positive images.
    labels, scores = [], []
    for path in paths:
        mask = read_mask(path)
        if not (mask == 1).any():
            continue
        valid = (mask == 0) | (mask == 1)
        labels.append(mask[valid])
        scores.append(predict(model, path, method, device)[valid])
    if not labels or not any((y == 0).any() for y in labels):
        raise ValueError("Evaluation needs both anomaly and background pixels in positive images.")
    y, s = np.concatenate(labels), np.concatenate(scores)
    return average_precision_score(y, s), fpr_at_95_tpr(s, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Quoted glob matching images with sibling labels_masks")
    source.add_argument("--preview", type=Path, help="Single RGB image, no mask required")
    parser.add_argument("--output", type=Path, help="Output PNG for --preview")
    parser.add_argument("--loadDir", type=Path, default=WEIGHTS)
    parser.add_argument("--loadWeights", default="erfnet_pretrained.pth")
    parser.add_argument("--method", choices=["maxlogit", "msp", "maxentropy"], default="maxlogit")
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if CUDA is available")
    args = parser.parse_args()
    if args.preview:
        if not args.output or args.output.suffix.lower() != ".png":
            parser.error("--preview requires --output with a .png filename")
        if args.output.exists():
            parser.error("Choose a new output filename to avoid overwriting an existing file")
    else:
        if args.output:
            parser.error("--output is only valid with --preview")
        paths = sorted(Path(p) for p in glob.glob(str(Path(args.input).expanduser())))
        if not paths:
            parser.error("No images matched --input")

    # Preserve the inference settings used for the notebook comparison.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model = load_model(args.loadDir / args.loadWeights, device)
    print(f"Loaded model | Method: {args.method}")
    if args.preview:
        from matplotlib import image as mpl_image

        score = predict(model, args.preview, args.method, device)
        mpl_image.imsave(args.output, score, cmap="inferno")
        print(f"Saved {args.output} (brighter pixels have higher anomaly scores)")
    else:
        ap, fpr = evaluate(model, paths, args.method, device)
        print(f"AuPRC: {ap*100:.2f}%  |  FPR95: {fpr*100:.2f}%")


if __name__ == "__main__":
    main()
