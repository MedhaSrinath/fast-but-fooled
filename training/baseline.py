# Step 1: normal ResNet-18 on Waterbirds (no early exits yet)
# In Colab, first run:  !pip install wilds
import copy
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
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

# 1. Load the data (downloads the first time)
data = get_dataset(dataset="waterbirds", download=True, root_dir="data")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # same normalisation the pretrained model was trained with
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

splits = {s: data.get_subset(s, transform=transform) for s in ["train", "val", "test"]}
loaders = {s: DataLoader(d, batch_size=BATCH, shuffle=(s == "train"), num_workers=2)
           for s, d in splits.items()}

# label y: 0 = land bird, 1 = waterbird
# background: 0 = land, 1 = water
# group number = 2 * y + background
GROUPS = ["land bird on land", "land bird on water",
          "waterbird on land", "waterbird on water"]


def group_ids(metadata):
    background, y = metadata[:, 0], metadata[:, 1]
    return 2 * y + background


# 2. Count the images in each group
for name, subset in splits.items():
    counts = torch.bincount(group_ids(subset.metadata_array), minlength=4)
    print(f"\n{name}:")
    for group, count in zip(GROUPS, counts.tolist()):
        print(f"  {group}: {count}")

# 3. Pretrained ResNet-18 with a new 2-class final layer
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)


# 4. Accuracy for each group
@torch.no_grad()
def evaluate(loader):
    model.eval()
    correct = torch.zeros(4)
    total = torch.zeros(4)
    for images, labels, metadata in loader:
        preds = model(images.to(device)).argmax(dim=1).cpu()
        groups = group_ids(metadata)
        total += torch.bincount(groups, minlength=4).float()
        correct += torch.bincount(groups[preds == labels], minlength=4).float()
    group_acc = correct / total
    overall = (correct.sum() / total.sum()).item()
    return overall, group_acc


def report(overall, group_acc):
    print(f"  overall (this split): {overall:.1%}")
    for group, acc in zip(GROUPS, group_acc.tolist()):
        print(f"  {group}: {acc:.1%}")
    print(f"  worst group: {group_acc.min().item():.1%}")


# 5. Train, keeping the model with the best worst-group VALIDATION accuracy
best_score, best_weights = -1.0, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for images, labels, _ in loaders["train"]:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(labels)

    overall, group_acc = evaluate(loaders["val"])
    print(f"\nEpoch {epoch}: train loss {running_loss / len(splits['train']):.3f}")
    report(overall, group_acc)
    if group_acc.min().item() > best_score:
        best_score = group_acc.min().item()
        best_weights = copy.deepcopy(model.state_dict())

# 6. Test the chosen model
model.load_state_dict(best_weights)
torch.save(best_weights, "resnet18_baseline.pt")
print("\nTEST results:")
report(*evaluate(loaders["test"]))