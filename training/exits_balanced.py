# Step 4: same early-exit model, with group-balanced training
# Needs exits.py in the same folder.
# In Colab, first run:  !pip install wilds
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from wilds import get_dataset

SEED = 42
EPOCHS = 10
BATCH = 64
from exits import EarlyExitResNet, group_ids, evaluate, report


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
    loaders = {s: DataLoader(splits[s], batch_size=BATCH, num_workers=2)
               for s in ["val", "test"]}

    # rarer groups are picked more often, so each group appears about equally
    train_groups = group_ids(splits["train"].metadata_array)
    weights = 1.0 / torch.bincount(train_groups, minlength=4)[train_groups].double()
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    loaders["train"] = DataLoader(splits["train"], batch_size=BATCH, sampler=sampler,
                                  num_workers=2)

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
            torch.save(model.state_dict(), "resnet18_exits_balanced.pt")
            print("  saved as best model so far")

    model.load_state_dict(torch.load("resnet18_exits_balanced.pt", map_location=device))
    print("\nTEST results (every image answered at every exit):")
    report(*evaluate(model, loaders["test"], device))


if __name__ == "__main__":
    main()
