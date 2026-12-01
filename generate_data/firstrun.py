"""
gets the scans out of the folders and into PyTorch for training.

Data Pipeline:

    data/test/ (folders of .npz files, & index.csv listing every scan)
    
    | using SynthScans (a Pytorch Dataset) reads index.csv, then loads and preprocesses a scan each time you ask for one (ds[i])
    V
        ds

        | Subset decides train & test scans
        V
    
    train_set, test_set
    
            | DataLoader asks its Dataset for several scans and stacks them together
            V

            batches

                | TinyPointNet scores each batch, the loss measures how wrong the scores are, and the optimizer adjusts the weights
                V

                trained model (saved to tiny_pointnet.pt)
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from facesim.datasets import SynthScans
from tinypointnet import TinyPointNet

DATA = Path(__file__).parent / "data" / "test" # the folder facesim.generate wrote to
TEST_PER_PERSON = 1 # scans held out per person for testing (use 5 once you have 30 per person)
BATCH_SIZE = 4 # faces per batch (use 16 once you have more data)
EPOCHS = 30 # passes through all the training scans
LEARNING_RATE = 1e-3 # how big each weight nudge is (the PointNet paper's starting value)

random.seed(0) # same train/test split every run
torch.manual_seed(0)  # same shuffle order every run


# Step 1: look inside the folders (only to see the raw data)

# index.csv is a table with one row per scan, so SynthScans knows which whose face each file is
with open(DATA / "index.csv") as f:
    index_rows = list(csv.DictReader(f))
print(f"index.csv: {len(index_rows)} rows. First row: {index_rows[0]}")

# A .npz file is several named NumPy arrays zipped together
# "points" is the raw scan w/ every point the virtual scanner decoded in meters
raw = np.load(DATA / index_rows[0]["path"])
print(f"{index_rows[0]['path']} holds arrays {raw.files}")
print(f"Raw points: {raw['points'].shape}, in meters; distance from camera "
      f"{raw['points'][:, 2].min():.2f} to {raw['points'][:, 2].max():.2f} m")


# Step 2: folders -> Dataset

# Creating SynthScans doesn't load any scans (it only reads index.csv)
# Each .npz file is loaded one at a time later when you ask for ds[i] (keeps memory smaller)

#   split=None: keep every person (split by scan later)
#   kinds=("live",): skip photo spoofs
ds = SynthScans(DATA, split=None, kinds=("live",))
print(f"Dataset: {len(ds)} scans of {ds.n_identities} people")

# ds[0] runs SynthScans.__getitem__ in facesim/datasets.py, which
#   - loads the .npz file listed in row 0 of index.csv
#   - preprocesses it (nose tip, 9.5 cm crop, center, 2048 points, divide by 0.1 m)
#   - returns a dictionary of tensors
sample = ds[0]
print("One scan: points", tuple(sample["points"].shape), sample["points"].dtype,
      "| person", int(sample["identity"]), "| live", float(sample["live"]))
print(f"  same scan after preprocessing: nose at (0, 0, 0), values from "
      f"{sample['points'].min():.2f} to {sample['points'].max():.2f} (units of 10 cm)")


# Step 3: split the scans into train & test sets
# Everybody is in both sets, but test scans aren't trained on

# group the scan numbers by person
scans_by_person = defaultdict(list)
for i, row in enumerate(ds.rows): # ds.rows is index.csv, one dict per scan
    scans_by_person[row["identity"]].append(i)

# shuffle each person's scans and hold the first few out for testing
train_idx, test_idx = [], []
for person, scan_numbers in sorted(scans_by_person.items()):
    random.shuffle(scan_numbers)
    test_idx += scan_numbers[:TEST_PER_PERSON]
    train_idx += scan_numbers[TEST_PER_PERSON:]

# subset is a Dataset that holds a list of scan numbers (it doesnt copy any data)
# it passes requests through to ds (train_set[0] returns ds[train_idx[0]])
train_set = Subset(ds, train_idx)
test_set = Subset(ds, test_idx)
print(f"Split: {len(train_set)} training scans, {len(test_set)} test scans")


# Step 4: Dataset -> DataLoader

# A DataLoader asks its Dataset for [batch_size] scans at a time and stacks them
# Each scan is a dictionary, so each batch is a dict of stacked tensors
#
# shuffle=True: a new random order every epoch
# drop_last=True: skip a final batch if it's just partial
# num_workers=0: load in this process
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Loaders: {len(train_loader)} training batches and {len(test_loader)} test batches per epoch")

# Looping over a DataLoader gives one batch at a time
# Take the first batch to see what the model will receive
batch = next(iter(train_loader))
print("One batch: points", tuple(batch["points"].shape),
      "| people in it", batch["identity"].tolist())



# Step 5: model, loss function, and optimizer

# one output score per person (the count comes from the Dataset, so it stays right with more people)
model = TinyPointNet(num_classes=ds.n_identities)

# the loss measures how wrong the scores are (large when the right person gets a low score)
# random guessing among N people gives about ln(N), so ~ 1.61 for 5 people
loss_fn = nn.CrossEntropyLoss()

# the optimizer nudges every weight in the model to lower the loss
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
n_weights = sum(w.numel() for w in model.parameters())
print(f"Model: TinyPointNet, {n_weights:,} weights, {ds.n_identities} classes")


# Step 6: training loop

# accuracy on the test scans (scans the model never trains on)
def test_accuracy():
    model.eval() # dropout off, BatchNorm uses averages saved during training (so a batch of 1 works)
    correct, total = 0, 0
    with torch.no_grad(): # not training here, so skip the gradient bookkeeping
        for batch in test_loader:
            scores = model(batch["points"])
            predicted = scores.argmax(dim=1) # index of the highest score = predicted person
            correct += (predicted == batch["identity"]).sum().item()
            total += len(predicted)
    return correct / total

# one epoch = one pass through every training scan
for epoch in range(1, EPOCHS + 1):
    model.train() # dropout is on, so BatchNorm uses the current batch
    loss_sum, correct, total = 0.0, 0, 0
    for batch in train_loader:
        points, labels = batch["points"], batch["identity"]
        scores = model(points) # 1. guess: one row of scores per face
        loss = loss_fn(scores, labels) # 2. measure how wrong the guess was
        optimizer.zero_grad() # 3. clear the last batch's nudge directions
        loss.backward() # 4. work out which way to nudge each weight
        optimizer.step() # 5. nudge them

        # running totals for the printout
        # (train accuracy is measured with dropout on, so its just a rough number)
        loss_sum += loss.item() * len(labels)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        total += len(labels)

    print(f"Epoch {epoch:2d} | loss {loss_sum / total:.3f} | "
          f"train acc {correct / total:.0%} | test acc {test_accuracy():.0%}")

# save the learned weights (load them later with model.load_state_dict(torch.load(path)))
torch.save(model.state_dict(), Path(__file__).parent / "tiny_pointnet.pt")
print("Saved weights to tiny_pointnet.pt")
