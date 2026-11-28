# Step 5: Grad-CAM for each exit
# Needs exits.py and a saved model in the same folder.
# In Colab, first run:  !pip install wilds
#   !python gradcam.py resnet18_exits.pt
#   !python gradcam.py resnet18_exits_balanced.pt
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import transforms
from wilds import get_dataset

from exits import EarlyExitResNet, GROUPS, EXITS, group_ids

PER_GROUP = 2
SEED = 42
CLASSES = ["land bird", "waterbird"]
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def gradcam(model, x):
    """x: one prepared image, shape [1, 3, 224, 224].
    Returns, for each exit: (predicted class, confidence, heatmap 224x224).
    Each heatmap explains the class that exit predicted."""
    model.eval()
    results = []
    with torch.enable_grad():
        a1 = model.layer2(model.layer1(model.stem(x)))
        a2 = model.layer3(a1)
        a3 = model.layer4(a2)
        for acts, head in [(a1, model.exit1), (a2, model.exit2), (a3, model.final)]:
            logits = head(acts)
            pred = logits.argmax(1).item()
            conf = logits.softmax(1)[0, pred].item()
            grads = torch.autograd.grad(logits[0, pred], acts, retain_graph=True)[0]
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0].detach().cpu()
            if cam.max() > 0:
                cam = cam / cam.max()   # scaled separately for each picture
            results.append((pred, conf, cam))
    return results


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "resnet18_exits.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Model file:", path)

    data = get_dataset(dataset="waterbirds", download=True, root_dir="data")
    test = data.get_subset("test")        # no transform: keeps the original picture
    groups = group_ids(test.metadata_array)

    # random but fixed pick, so both models get the same images (no cherry-picking)
    generator = torch.Generator().manual_seed(SEED)
    chosen = []
    for g in range(4):
        index = torch.where(groups == g)[0]
        order = torch.randperm(len(index), generator=generator)[:PER_GROUP]
        chosen += [(i, g) for i in index[order].tolist()]

    model = EarlyExitResNet(weights=None)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()

    fig, axes = plt.subplots(len(chosen), 4, figsize=(13, 3.4 * len(chosen)),
                             squeeze=False)
    for row, (i, g) in enumerate(chosen):
        image, label, _ = test[i]
        image = image.resize((224, 224))
        label = int(label)
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Group: {GROUPS[g]}\n(test image {i})", fontsize=10)
        results = gradcam(model, transform(image).unsqueeze(0).to(device))
        for col, (pred, conf, cam) in enumerate(results, start=1):
            mark = "correct" if pred == label else "WRONG"
            axes[row, col].imshow(image)
            axes[row, col].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            note = "" if cam.max() > 0 else " (blank map)"
            axes[row, col].set_title(
                f"{EXITS[col - 1]}: {CLASSES[pred]}\n{conf:.0%} confident, {mark}{note}",
                fontsize=10)
        for ax in axes[row]:
            ax.axis("off")

    name = "gradcam_" + os.path.splitext(os.path.basename(path))[0] + ".png"
    fig.tight_layout()
    fig.savefig(name, dpi=110)
    print("Saved:", name)


if __name__ == "__main__":
    main()
