# Step 2: ResNet-18 with two early exits on Waterbirds
# In Colab, first run:  !pip install wilds
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from wilds import get_dataset

SEED = 42
EPOCHS = 10
BATCH = 64
EXITS = ["Exit 1", "Exit 2", "Final"]
GROUPS = ["land bird on land", "land bird on water",
          "waterbird on land", "waterbird on water"]


class EarlyExitResNet(nn.Module):
    def __init__(self, weights=models.ResNet18_Weights.IMAGENET1K_V1):
        super().__init__()
        net = models.resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.exit1 = self.make_head(128)   # after layer2
        self.exit2 = self.make_head(256)   # after layer3
        self.final = self.make_head(512)   # after layer4

    @staticmethod
    def make_head(channels):
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Linear(channels, 2))

    def forward(self, x):
        x = self.layer2(self.layer1(self.stem(x)))
        out1 = self.exit1(x)
        x = self.layer3(x)
        out2 = self.exit2(x)
        out3 = self.final(self.layer4(x))
        return [out1, out2, out3]


def group_ids(metadata):
    # metadata columns: background (0 land, 1 water), y (0 land bird, 1 waterbird)
    return 2 * metadata[:, 1] + metadata[:, 0]


@torch.no_grad()
def evaluate(model, loader, device):
    # every image is answered at every exit
    model.eval()
    correct = torch.zeros(3, 4)
    total = torch.zeros(4)
    for images, labels, metadata in loader:
        outputs = model(images.to(device))
        groups = group_ids(metadata)
        total += torch.bincount(groups, minlength=4).float()
        for i, out in enumerate(outputs):
            preds = out.argmax(dim=1).cpu()
            correct[i] += torch.bincount(groups[preds == labels], minlength=4).float()
    return correct / total, correct.sum(dim=1) / total.sum()


def report(group_acc, overall):
    for i, name in enumerate(EXITS):
        a = group_acc[i].tolist()
        print(f"  {name}: overall (this split) {overall[i].item():.1%}, "
              f"worst group {min(a):.1%}")
        for group, acc in zip(GROUPS, a):
            print(f"      {group}: {acc:.1%}")
        # gap = usual background minus unusual background (percentage points)
        print(f"      waterbird gap: {100 * (a[3] - a[2]):.1f} points")
        print(f"      land bird gap: {100 * (a[0] - a[1]):.1f} points")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    data = get_dataset(dataset="waterbirds", download=True, root_dir="data")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    splits = {s: data.get_subset(s, transform=transform) for s in ["train", "val", "test"]}
    loaders = {s: DataLoader(d, batch_size=BATCH, shuffle=(s == "train"), num_workers=2)
               for s, d in splits.items()}

    model = EarlyExitResNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9,
                                weight_decay=1e-4)

    best_score = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            # add up the losses from all three exits
            loss = sum(loss_fn(out, labels) for out in model(images))
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)

        group_acc, overall = evaluate(model, loaders["val"], device)
        print(f"\nEpoch {epoch}: total train loss {running_loss / len(splits['train']):.3f}")
        report(group_acc, overall)

        # keep the model with the best average of the three worst-group scores
        score = group_acc.min(dim=1).values.mean().item()
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), "resnet18_exits.pt")
            print("  saved as best model so far")

    model.load_state_dict(torch.load("resnet18_exits.pt", map_location=device))
    print("\nTEST results (every image answered at every exit):")
    report(*evaluate(model, loaders["test"], device))


if __name__ == "__main__":
    main()