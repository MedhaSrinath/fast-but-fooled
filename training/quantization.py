# Step 6: 8-bit quantization with ONNX Runtime, compared on the CPU (no training)
# Needs exits.py, evaluation.py and a saved model in the same folder.
# In Colab, first run:  !pip install wilds onnx onnxruntime
#   !python quantization.py resnet18_exits.pt
#   !python quantization.py resnet18_exits_balanced.pt
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader
from torchvision import transforms
from wilds import get_dataset

from exits import EarlyExitResNet, GROUPS, EXITS, group_ids
from evaluation import apply_rule, group_accuracy

CALIBRATION_IMAGES = 300
TIMING_IMAGES = 200
OUTPUTS = ["exit1", "exit2", "final"]


class Calibration(CalibrationDataReader):
    def __init__(self, images):
        self.items = iter([{"image": x[None].numpy()} for x in images])

    def get_next(self):
        return next(self.items, None)


def session(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def collect(sess, loader):
    probs, labels, groups = [], [], []
    for images, y, metadata in loader:
        outputs = sess.run(OUTPUTS, {"image": images.numpy()})
        probs.append(torch.stack([torch.from_numpy(o).softmax(1) for o in outputs], dim=1))
        labels.append(y)
        groups.append(group_ids(metadata))
    conf, preds = torch.cat(probs).max(dim=2)
    labels, groups = torch.cat(labels), torch.cat(groups)
    return conf, preds, preds == labels[:, None], groups


def speed(sess, images):
    for x in images[:10]:                       # warm-up
        sess.run(OUTPUTS, {"image": x})
    runs = []
    for _ in range(5):
        start = time.perf_counter()
        for x in images:
            sess.run(OUTPUTS, {"image": x})
        runs.append(1000 * (time.perf_counter() - start) / len(images))
    return sorted(runs)[2]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "resnet18_exits.pt"
    # levels chosen earlier on validation data with the unquantized models
    chosen = 0.6 if "balanced" in path else 0.99
    name = os.path.splitext(os.path.basename(path))[0]
    print("Model file:", path)

    data = get_dataset(dataset="waterbirds", download=True, root_dir="data")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train = data.get_subset("train", transform=transform)
    test = data.get_subset("test", transform=transform)
    loader = DataLoader(test, batch_size=64, num_workers=2)

    model = EarlyExitResNet(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    fp32, prepared, int8 = f"{name}_fp32.onnx", f"{name}_prep.onnx", f"{name}_int8.onnx"
    torch.onnx.export(model, torch.randn(1, 3, 224, 224), fp32,
                      input_names=["image"], output_names=OUTPUTS,
                      dynamic_axes={k: {0: "batch"} for k in ["image"] + OUTPUTS},
                      opset_version=17, dynamo=False)

    # calibration uses random TRAINING images only (labels are not used)
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))
    calibration = [train[i][0] for i in pick[:CALIBRATION_IMAGES].tolist()]
    quant_pre_process(fp32, prepared)
    quantize_static(prepared, int8, Calibration(calibration),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)

    results = {}
    for label, file in [("32-bit", fp32), ("8-bit", int8)]:
        print(f"\nTesting {label} model on the CPU (this takes a while)...", flush=True)
        results[label] = collect(session(file), loader)

    print("\n===== SIZE =====")
    sizes = {"32-bit": os.path.getsize(fp32) / 1e6, "8-bit": os.path.getsize(int8) / 1e6}
    for label, mb in sizes.items():
        print(f"  {label}: {mb:.1f} MB")

    print("\n===== TEST accuracy (every image answered at every exit) =====")
    for i, exit_name in enumerate(EXITS):
        print(f"\n{exit_name}")
        for label, (conf, preds, correct, groups) in results.items():
            acc = group_accuracy(correct[:, i], groups)
            text = " | ".join(f"{g}: {a:.1%}" for g, a in zip(GROUPS, acc))
            print(f"  {label}: {text} | worst group: {min(acc):.1%}")
            confident = (~correct[:, i]) & (conf[:, i] >= 0.9)
            print(f"      wrong and at least 90% confident: {confident.sum().item()} images")
        changed = (results["32-bit"][1][:, i] != results["8-bit"][1][:, i]).sum().item()
        print(f"  answers changed by quantization: {changed}/{len(test)}")

    print(f"\n===== Exit rule at level {chosen} (TEST) =====")
    for label, (conf, preds, correct, groups) in results.items():
        used, ok = apply_rule(conf, correct, chosen)
        print(f"  {label}: left early {(used < 2).float().mean().item():.1%}, "
              f"worst group {min(group_accuracy(ok, groups)):.1%}")

    print("\n===== CPU speed: full model, all three exits, one image at a time =====")
    pick = torch.randperm(len(test), generator=torch.Generator().manual_seed(42))
    images = [test[i][0][None].numpy() for i in pick[:TIMING_IMAGES].tolist()]
    for label, file in [("32-bit", fp32), ("8-bit", int8)]:
        print(f"  {label}: {speed(session(file), images):.2f} ms per image (middle of 5 runs)")

    os.remove(prepared)
    print("\nSaved:", fp32, "and", int8)


if __name__ == "__main__":
    main()

