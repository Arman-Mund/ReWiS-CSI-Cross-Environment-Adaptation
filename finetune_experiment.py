# Step 2 of the project, the main experiment.
# For a new room, we take only k samples per activity from that room.
# Then we check two things on the remaining samples of that room:
#   1. fine-tune: start from the A1 model and train the whole model on these k samples
#   2. scratch: train a new model only on these same k samples
# If fine-tuning is better, it means the A1 training was useful.
# We repeat this 5 times with different random samples, because with
# such small data one lucky or unlucky pick can change the result.
# This file runs only one value of k at a time (see K_VALUE below).

import csv
import os
import random
import statistics

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from load_data import load_room
from model import CNN

# settings, change these if needed
K_VALUE = 1  # change this to 2, 3 or 5 to run the next value
REPEATS = 5
EPOCHS = 30  # the training data here is very small, so 30 epochs is enough
BATCH_SIZE = 16
LEARNING_RATE = 0.001

HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(HERE, "results", "baseline_model.pth")
RESULTS = os.path.join(HERE, "results")

# zero-shot accuracy from step 1 (no new-room training at all), for the graph
ZERO_SHOT = {"test_A2": 0.0671, "test_A3": 0.1386}


def get_accuracy(model, X, y):
    # check how many samples the model gets right
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(y), 32):
            guess = model(X[i:i + 32]).argmax(1)
            correct += (guess == y[i:i + 32]).sum().item()
    return correct / len(y)


def train_model(model, X, y):
    # train the given model on the given small data and return it
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    data = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    for epoch in range(EPOCHS):
        model.train()
        for X_batch, y_batch in data:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
    return model


k = K_VALUE
all_scores = {}  # room -> (finetune scores list, scratch scores list)

for room in ["test_A2", "test_A3"]:
    X, y = load_room(room)
    finetune_scores = []
    scratch_scores = []

    for repeat in range(REPEATS):
        # pick k samples per class for training, the rest is for testing
        # a new seed every repeat, so every repeat picks different samples
        random.seed(100 * repeat + k)
        torch.manual_seed(100 * repeat + k)
        train_index = []
        test_index = []
        for class_no in range(4):
            index = [i for i in range(len(y)) if y[i] == class_no]
            random.shuffle(index)
            train_index = train_index + index[:k]
            test_index = test_index + index[k:]

        X_train, y_train = X[train_index], y[train_index]
        X_test, y_test = X[test_index], y[test_index]
        print(room, "k =", k, "repeat", repeat + 1,
              " train samples:", len(y_train), " test samples:", len(y_test))

        # 1. fine-tune the A1 model (whole model, no layer is frozen)
        model = CNN()
        model.load_state_dict(torch.load(MODEL_PATH))
        model = train_model(model, X_train, y_train)
        finetune_scores.append(get_accuracy(model, X_test, y_test))

        # 2. train a fresh model on the same samples
        model = CNN()
        model = train_model(model, X_train, y_train)
        scratch_scores.append(get_accuracy(model, X_test, y_test))

        print(room, "k =", k, "repeat", repeat + 1,
              " fine-tune:", round(finetune_scores[-1], 4),
              " scratch:", round(scratch_scores[-1], 4))

    all_scores[room] = (finetune_scores, scratch_scores)
    print(room, "k =", k, " MEAN  fine-tune:", round(statistics.mean(finetune_scores), 4),
          "+/-", round(statistics.stdev(finetune_scores), 4),
          " scratch:", round(statistics.mean(scratch_scores), 4),
          "+/-", round(statistics.stdev(scratch_scores), 4))

# save a small text summary for this k value
os.makedirs(RESULTS, exist_ok=True)
txt_path = os.path.join(RESULTS, "k" + str(k) + "_results.txt")
with open(txt_path, "w") as f:
    f.write("Step 2 results for k = " + str(k) + " (k samples per activity from the new room)\n")
    f.write("Each value is the mean of " + str(REPEATS) + " repeats, +/- standard deviation.\n\n")
    for room in ["test_A2", "test_A3"]:
        ft, sc = all_scores[room]
        f.write(room + " (zero-shot accuracy from step 1: " + str(ZERO_SHOT[room]) + ")\n")
        for i in range(REPEATS):
            f.write("  repeat " + str(i + 1) + ": fine-tune " + str(round(ft[i], 4)) +
                    ", scratch " + str(round(sc[i], 4)) + "\n")
        f.write("  MEAN: fine-tune " + str(round(statistics.mean(ft), 4)) + " +/- " +
                str(round(statistics.stdev(ft), 4)) +
                ", scratch " + str(round(statistics.mean(sc), 4)) + " +/- " +
                str(round(statistics.stdev(sc), 4)) + "\n\n")
print("summary saved to", txt_path)

# add this k to the common csv table (replace the row if this k was run before)
csv_path = os.path.join(RESULTS, "finetune_results.csv")
rows = []
if os.path.exists(csv_path):
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if int(row["k"]) != k:
                rows.append(row)
for room in ["test_A2", "test_A3"]:
    ft, sc = all_scores[room]
    rows.append({"room": room, "k": k,
                 "finetune_mean": round(statistics.mean(ft), 4),
                 "finetune_std": round(statistics.stdev(ft), 4),
                 "scratch_mean": round(statistics.mean(sc), 4),
                 "scratch_std": round(statistics.stdev(sc), 4)})
rows.sort(key=lambda r: (r["room"], int(r["k"])))
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["room", "k", "finetune_mean", "finetune_std",
                                           "scratch_mean", "scratch_std"])
    writer.writeheader()
    writer.writerows(rows)
print("table saved to", csv_path)

# graph 1: grouped bars per room - zero-shot, fine-tune and scratch for this k
room_names = ["A2", "A3"]
ft_means = [statistics.mean(all_scores[r][0]) for r in ["test_A2", "test_A3"]]
ft_stds = [statistics.stdev(all_scores[r][0]) for r in ["test_A2", "test_A3"]]
sc_means = [statistics.mean(all_scores[r][1]) for r in ["test_A2", "test_A3"]]
sc_stds = [statistics.stdev(all_scores[r][1]) for r in ["test_A2", "test_A3"]]
zs = [ZERO_SHOT["test_A2"], ZERO_SHOT["test_A3"]]

fig, ax = plt.subplots(figsize=(7, 5))
x = [0, 1]
w = 0.25
bars1 = ax.bar([i - w for i in x], zs, w, label="zero-shot (step 1)")
bars2 = ax.bar(x, ft_means, w, yerr=ft_stds, capsize=4, label="fine-tune, k = " + str(k))
bars3 = ax.bar([i + w for i in x], sc_means, w, yerr=sc_stds, capsize=4, label="from scratch, k = " + str(k))
for bars in [bars1, bars2, bars3]:
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(room_names)
ax.set_xlabel("new room")
ax.set_ylabel("accuracy")
ax.set_ylim(0, 1)
ax.set_title("Accuracy for k = " + str(k) + " (mean of " + str(REPEATS) + " repeats)", pad=14)
ax.legend()
ax.grid(True, axis="y")
plt.tight_layout()
graph1_path = os.path.join(RESULTS, "k" + str(k) + "_comparison.png")
plt.savefig(graph1_path)
print("graph saved to", graph1_path)

# graph 2: accuracy of every repeat, so we can see how much the pick matters
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, room, name in zip(axes, ["test_A2", "test_A3"], room_names):
    ft, sc = all_scores[room]
    repeats_x = list(range(1, REPEATS + 1))
    ax.plot(repeats_x, ft, marker="o", label="fine-tune")
    ax.plot(repeats_x, sc, marker="s", label="from scratch")
    ax.set_title(name)
    ax.set_xlabel("repeat")
    ax.set_ylabel("accuracy")
    ax.set_xticks(repeats_x)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
graph2_path = os.path.join(RESULTS, "k" + str(k) + "_repeats.png")
plt.savefig(graph2_path)
print("graph saved to", graph2_path)
