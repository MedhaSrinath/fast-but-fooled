# Step 3: confidence, exit rule and speed (no training)
# Needs exits.py and resnet18_exits.pt in the same folder.
# In Colab, first run:  !pip install wilds
import time

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from wilds import get_dataset

from exits import EarlyExitResNet, GROUPS, EXITS, group_ids

THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
TIMING_IMAGES = 500


@torch.no_grad()
def collect(model, loader, device):
    probs, labels, groups = [], [], []
    for images, y, metadata in loader:
        outputs = model(images.to(device))
        probs.append(torch.stack([o.softmax(dim=1) for o in outputs], dim=1).cpu())
        labels.append(y)
        groups.append(group_ids(metadata))
    conf, preds = torch.cat(probs).max(dim=2)   # each is [images, 3 exits]
    labels, groups = torch.cat(labels), torch.cat(groups)
    return conf, preds == labels[:, None], groups


def share(mask):
    return f"{mask.float().mean().item():.1%}" if len(mask) else "no images"


def confidence_report(conf, correct, groups):
    for i, name in enumerate(EXITS):
        print(f"\n{name}")
        for g, group in enumerate(GROUPS):
            in_group = groups == g
            wrong = in_group & ~correct[:, i]
            print(f"  {group}: accuracy {share(correct[in_group, i])}, "
                  f"wrong answers {wrong.sum().item()}/{in_group.sum().item()}, "
                  f"of those wrong, at least 90% confident: "
                  f"{share(conf[wrong, i] >= 0.9)}")


def apply_rule(conf, correct, threshold):
    # leave at the first exit that is confident enough, else use the final exit
    used = torch.full((len(conf),), 2)
    used[conf[:, 1] >= threshold] = 1
    used[conf[:, 0] >= threshold] = 0
    return used, correct[torch.arange(len(conf)), used]


def group_accuracy(is_correct, groups):
    return [is_correct[groups == g].float().mean().item() for g in range(4)]


def rule_report(conf, correct, groups, threshold):
    used, ok = apply_rule(conf, correct, threshold)
    print(f"\nThreshold {threshold}")
    print("  images leaving at: " + ", ".join(
        f"{n} {share(used == i)}" for i, n in enumerate(EXITS)))
    for g, group in enumerate(GROUPS):
        m = groups == g
        early = m & (used < 2)
        print(f"  {group}: accuracy {share(ok[m])} | left early {share(used[m] < 2)}"
              f" | accuracy of early leavers {share(ok[early])}")
    print(f"  worst group: {min(group_accuracy(ok, groups)):.1%}")


@torch.no_grad()
def run_one(model, x, threshold):
    # real early stopping: later layers only run if needed
    x = model.layer2(model.layer1(model.stem(x)))
    if threshold is not None:
        out = model.exit1(x)
        if out.softmax(1).max().item() >= threshold:
            return out.argmax(1).item()
    x = model.layer3(x)
    if threshold is not None:
        out = model.exit2(x)
        if out.softmax(1).max().item() >= threshold:
            return out.argmax(1).item()
    return model.final(model.layer4(x)).argmax(1).item()


def timed(model, images, threshold, device):
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for x in images:
        run_one(model, x, threshold)
    if device == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / len(images)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    data = get_dataset(dataset="waterbirds", download=True, root_dir="data")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    splits = {s: data.get_subset(s, transform=transform) for s in ["val", "test"]}
    loaders = {s: DataLoader(d, batch_size=64, num_workers=2) for s, d in splits.items()}

    model = EarlyExitResNet(weights=None)
    model.load_state_dict(torch.load("resnet18_exits.pt", map_location=device))
    model.to(device).eval()

    val = collect(model, loaders["val"], device)
    test = collect(model, loaders["test"], device)

    print("\n===== PART 1: confidence when wrong (TEST) =====")
    confidence_report(*test)

    print("\n===== PART 2: try thresholds (VALIDATION) =====")
    for t in THRESHOLDS:
        rule_report(*val, t)

    # choose on validation: best worst group; if tied, more images leave early
    def score(t):
        used, ok = apply_rule(val[0], val[1], t)
        return (round(min(group_accuracy(ok, val[2])), 4),
                (used < 2).float().mean().item())

    best = max(THRESHOLDS, key=score)
    print(f"\n===== PART 3: chosen threshold {best} on TEST =====")
    rule_report(*test, best)
    print("\nFor comparison, final exit only:")
    print(f"  worst group: {min(group_accuracy(test[1][:, 2], test[2])):.1%}")

    print("\n===== PART 4: speed, one image at a time =====")
    pick = torch.randperm(len(splits["test"]),
                          generator=torch.Generator().manual_seed(42))[:TIMING_IMAGES]
    images = [splits["test"][i][0].unsqueeze(0).to(device) for i in pick.tolist()]
    for x in images[:20]:          # warm-up, not timed
        run_one(model, x, None)
        run_one(model, x, 0.9)
    settings = {"final only": None, f"chosen ({best})": best}
    for t in [0.7, 0.9]:
        settings[f"threshold {t}"] = t
    times = {name: [] for name in settings}
    for _ in range(5):
        for name, t in settings.items():
            times[name].append(timed(model, images, t, device))
    for name, values in times.items():
        print(f"  {name}: {sorted(values)[2]:.2f} ms per image (middle of 5 runs)")


if __name__ == "__main__":
    main()