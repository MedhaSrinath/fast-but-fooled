from wilds import get_dataset

data = get_dataset(dataset="waterbirds", download=True, root_dir="data")

names = ["land bird on land", "land bird on water", "waterbird on land", "waterbird on water"]
for split in ["train", "val", "test"]:
    meta = data.get_subset(split).metadata_array
    groups = 2 * meta[:, 1] + meta[:, 0]  # bird type, background
    print(f"\n{split}")
    for i, name in enumerate(names):
        print(f" {name}: {(groups == i).sum().item()}")
