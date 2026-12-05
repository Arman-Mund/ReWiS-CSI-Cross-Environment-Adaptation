# Step 2 of the project, the main experiment.
# For a new room, we take only k samples per activity from that room.
# Then we check two things on the remaining samples of that room:
#   1. fine-tune: start from the A1 model and train the whole model on these k samples
#   2. scratch: train a new model only on these same k samples
# If fine-tuning is better, it means the A1 training was useful.
# We repeat this 5 times with different random samples, because with
# such small data one lucky or unlucky pick can change the result.
# This file runs only one value of k at a time (see K_VALUE below).
#
# Run this file from the main project folder:
#   python K1/Codes/finetune_experiment.py

import csv
import os
import random
import statistics

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from load_data import CLASSES, load_room
from model import CNN

# settings, change these if needed
K_VALUE = 1  # change this to 2, 3 or 5 to run the next value
REPEATS = 5
EPOCHS = 30  # the training data here is very small, so 30 epochs is enough
BATCH_SIZE = 16
LEARNING_RATE = 0.001

# the baseline model made in step 1 (this file is run from the main
# project folder, so the path starts there)
MODEL_PATH = os.path.join("Baseline", "Results", "baseline_model.pth")
# every result of this k goes into its own folder, for example
# K1/Results for k = 1, so the results of different k never get mixed
OUTPUT_FOLDER = "K" + str(K_VALUE) + "/Results"
RESULTS = OUTPUT_FOLDER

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


def get_predictions(model, X):
    # return the activity the model predicts for every sample
    model.eval()
    all_guess = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            all_guess.append(model(X[i:i + 32]).argmax(1))
    return torch.cat(all_guess)


def add_to_confusion(matrix, y, guess):
    # add one repeat's results to a confusion matrix
    # rows are the actual activity, columns are the predicted activity
    for true_label, guessed_label in zip(y.tolist(), guess.tolist()):
        matrix[true_label][guessed_label] += 1


def add_matrix(total_matrix, small_matrix):
    # add the counts of one small matrix into a total matrix
    for i in range(4):
        for j in range(4):
            total_matrix[i][j] += small_matrix[i][j]


def average_percent_matrix(matrices):
    # make one averaged confusion matrix from a list of count matrices:
    # first change every row of every matrix into percentages of that
    # row's total (per actual activity), then average over all matrices
    average = [[0.0] * 4 for _ in range(4)]
    for matrix in matrices:
        for i in range(4):
            row_total = sum(matrix[i])
            for j in range(4):
                average[i][j] += 100 * matrix[i][j] / row_total
    for i in range(4):
        for j in range(4):
            average[i][j] = average[i][j] / len(matrices)
    return average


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
all_confusion = {}  # room -> (finetune confusion matrix, scratch confusion matrix)
# every single repeat's confusion matrix, for both rooms together
# (5 repeats x 2 rooms = 10 matrices per method, used for the averaged graph)
repeat_matrices = [[], []]  # [finetune matrices, scratch matrices]

for room in ["test_A2", "test_A3"]:
    X, y = load_room(room)
    finetune_scores = []
    scratch_scores = []
    # confusion counts are added over all the repeats, so at the end the
    # total of each matrix is REPEATS times the test size of that room
    finetune_matrix = [[0] * 4 for _ in range(4)]
    scratch_matrix = [[0] * 4 for _ in range(4)]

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
        one_matrix = [[0] * 4 for _ in range(4)]
        add_to_confusion(one_matrix, y_test, get_predictions(model, X_test))
        add_matrix(finetune_matrix, one_matrix)
        repeat_matrices[0].append(one_matrix)

        # 2. train a fresh model on the same samples
        model = CNN()
        model = train_model(model, X_train, y_train)
        scratch_scores.append(get_accuracy(model, X_test, y_test))
        one_matrix = [[0] * 4 for _ in range(4)]
        add_to_confusion(one_matrix, y_test, get_predictions(model, X_test))
        add_matrix(scratch_matrix, one_matrix)
        repeat_matrices[1].append(one_matrix)

        print(room, "k =", k, "repeat", repeat + 1,
              " fine-tune:", round(finetune_scores[-1], 4),
              " scratch:", round(scratch_scores[-1], 4))

    all_scores[room] = (finetune_scores, scratch_scores)
    all_confusion[room] = (finetune_matrix, scratch_matrix)
    print(room, "k =", k, " MEAN  fine-tune:", round(statistics.mean(finetune_scores), 4),
          "+/-", round(statistics.stdev(finetune_scores), 4),
          " scratch:", round(statistics.mean(scratch_scores), 4),
          "+/-", round(statistics.stdev(scratch_scores), 4))

# averaged confusion matrices: every repeat's matrix (both rooms, so
# 10 matrices per method) is changed into row percentages first, and
# then those percentage matrices are averaged
averaged_matrices = [average_percent_matrix(repeat_matrices[0]),
                     average_percent_matrix(repeat_matrices[1])]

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

# write the confusion matrices at the end of the same text file
# the counts of all the repeats are added together, so each matrix
# has REPEATS times the test size of that room in total
with open(txt_path, "a") as f:
    f.write("Confusion matrices (counts added over the " + str(REPEATS) + " repeats)\n")
    f.write("Rows are the actual activity, columns are the predicted activity.\n\n")
    for room in ["test_A2", "test_A3"]:
        for method, matrix in [("fine-tune", all_confusion[room][0]),
                               ("from scratch", all_confusion[room][1])]:
            f.write(room + " " + method + ":\n")
            f.write("actual \\ predicted: " + " ".join(CLASSES) + "\n")
            for i, class_name in enumerate(CLASSES):
                counts = " ".join(str(matrix[i][j]) for j in range(4))
                f.write(class_name + ": " + counts + "\n")
            f.write("\n")
print("confusion matrices written to", txt_path)

# write the averaged confusion matrices (row percentages) after them
with open(txt_path, "a") as f:
    f.write("Averaged confusion matrices (row %, averaged over the " + str(REPEATS) +
            " repeats and both rooms)\n")
    f.write("Each row adds up to 100%. Rows are the actual activity, " +
            "columns are the predicted activity.\n\n")
    for method, matrix in [("fine-tune", averaged_matrices[0]),
                           ("from scratch", averaged_matrices[1])]:
        f.write(method + ":\n")
        f.write("actual \\ predicted: " + " ".join(CLASSES) + "\n")
        for i, class_name in enumerate(CLASSES):
            counts = " ".join(str(round(matrix[i][j], 1)) for j in range(4))
            f.write(class_name + ": " + counts + "\n")
        f.write("\n")
print("averaged confusion matrices written to", txt_path)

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

# graph 3: confusion matrices, counts added over all the repeats
# top row is fine-tune, bottom row is from scratch (A2 first, then A3)
panels = [("test_A2", 0, "A2 fine-tune"), ("test_A3", 0, "A3 fine-tune"),
          ("test_A2", 1, "A2 from scratch"), ("test_A3", 1, "A3 from scratch")]
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (room, method_no, title) in zip(axes.flat, panels):
    matrix = all_confusion[room][method_no]
    mean_acc = statistics.mean(all_scores[room][method_no])
    ax.imshow(matrix, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title + " (mean accuracy " + str(round(mean_acc, 3)) + ")")
plt.tight_layout()
graph3_path = os.path.join(RESULTS, "k" + str(k) + "_confusion_matrix.png")
plt.savefig(graph3_path)
print("graph saved to", graph3_path)

# graph 4: the main confusion graph - the averaged matrices, one panel
# for fine-tune and one for scratch, cells show the averaged row %
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, matrix, title in zip(axes, averaged_matrices,
                             ["Fine-tune (k = " + str(k) + ", averaged)",
                              "Scratch (k = " + str(k) + ", averaged)"]):
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(round(matrix[i][j], 1)) + "%", ha="center", va="center")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
plt.tight_layout()
graph4_path = os.path.join(RESULTS, "k" + str(k) + "_confusion_matrix_avg.png")
plt.savefig(graph4_path)
print("graph saved to", graph4_path)
