# Step 1 of the project.
# Train the CNN on room A1, then test the same model on room A2 and A3
# without any training on them. This shows how much accuracy drops
# when the room changes.
#
# Run this file from the main project folder:
#   python Baseline/Codes/train_baseline.py

import os
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from load_data import CLASSES, load_room
from model import CNN

# settings, change these if needed
EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.001
SEED = 0

torch.manual_seed(SEED)
random.seed(SEED)

# all results of this step are saved in the Baseline/Results folder
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "..", "Results")


def get_accuracy(model, X, y):
    # check how many samples the model gets right
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(y), 32):
            output = model(X[i:i + 32])
            guess = output.argmax(1)
            correct += (guess == y[i:i + 32]).sum().item()
    return correct / len(y)


def get_predictions(model, X):
    # return the activity number the model predicts for every sample
    model.eval()
    guesses = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            guesses.append(model(X[i:i + 32]).argmax(1))
    return torch.cat(guesses)


# load room A1 data
X, y = load_room("train_A1")
print("total A1 samples:", len(y))

# split A1 into train and validation, keeping every class in both parts
# we take 20% of each class for validation
train_index = []
val_index = []
for class_no in range(4):
    index = [i for i in range(len(y)) if y[i] == class_no]
    random.shuffle(index)
    val_count = int(0.2 * len(index))
    val_index = val_index + index[:val_count]
    train_index = train_index + index[val_count:]

X_train, y_train = X[train_index], y[train_index]
X_val, y_val = X[val_index], y[val_index]
print("train:", len(y_train), " validation:", len(y_val))

# make the model and train it
model = CNN()
print("model parameters:", sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.CrossEntropyLoss()
train_data = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

# save the accuracy after every epoch, so we can see how training went
os.makedirs(RESULTS_FOLDER, exist_ok=True)
log_path = os.path.join(RESULTS_FOLDER, "training_log.txt")
log_file = open(log_path, "w")
log_file.write("epoch, train accuracy, val accuracy\n")

train_acc_list = []
val_acc_list = []
for epoch in range(EPOCHS):
    model.train()
    for X_batch, y_batch in train_data:
        optimizer.zero_grad()
        loss = loss_fn(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
    train_acc = get_accuracy(model, X_train, y_train)
    val_acc = get_accuracy(model, X_val, y_val)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)
    print("epoch", epoch + 1, " train accuracy:", round(train_acc, 3), " val accuracy:", round(val_acc, 3))
    log_file.write(str(epoch + 1) + ", " + str(round(train_acc, 4)) + ", " + str(round(val_acc, 4)) + "\n")

log_file.close()
print("training log written to", log_path)

# save the trained model, the fine-tuning file will load it again
model_path = os.path.join(RESULTS_FOLDER, "baseline_model.pth")
torch.save(model.state_dict(), model_path)
print("model saved to", model_path)

# now test the same model on the other two rooms, no training on them
X_a2, y_a2 = load_room("test_A2")
acc_a2 = get_accuracy(model, X_a2, y_a2)
print("zero-shot accuracy on A2:", round(acc_a2, 3))

X_a3, y_a3 = load_room("test_A3")
acc_a3 = get_accuracy(model, X_a3, y_a3)
print("zero-shot accuracy on A3:", round(acc_a3, 3))

# write the three main numbers in a small text file
result_path = os.path.join(RESULTS_FOLDER, "baseline_results.txt")
with open(result_path, "w") as f:
    f.write("Baseline results (model trained on A1 only)\n")
    f.write("A1 validation accuracy: " + str(round(val_acc, 4)) + "\n")
    f.write("A2 zero-shot accuracy: " + str(round(acc_a2, 4)) + "\n")
    f.write("A3 zero-shot accuracy: " + str(round(acc_a3, 4)) + "\n")
print("results written to", result_path)

# make the graphs for the results folder
results_folder = RESULTS_FOLDER

# graph 1: how accuracy changed during training
plt.figure()
plt.plot(range(1, EPOCHS + 1), train_acc_list, label="train")
plt.plot(range(1, EPOCHS + 1), val_acc_list, label="validation")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.title("Training on room A1")
plt.legend()
plt.savefig(os.path.join(results_folder, "training_curve.png"))
plt.close()

# graph 2: accuracy in the three rooms, side by side
room_names = ["A1 (validation)", "A2 (new room)", "A3 (new room)"]
room_acc = [val_acc, acc_a2, acc_a3]
plt.figure()
bars = plt.bar(room_names, room_acc)
plt.bar_label(bars, fmt="%.3f")
plt.ylabel("accuracy")
plt.ylim(0, 1.15)  # keep some space above the bars so the numbers are easy to read
plt.title("Accuracy in the three rooms (model trained on A1 only)")
plt.savefig(os.path.join(results_folder, "room_accuracy.png"))
plt.close()

# graph 3: confusion matrices, which activities get mixed up in each room
all_data = [(X_val, y_val, "A1 validation"), (X_a2, y_a2, "A2"), (X_a3, y_a3, "A3")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (X_room, y_room, title) in zip(axes, all_data):
    guess = get_predictions(model, X_room)
    matrix = torch.zeros(4, 4, dtype=torch.int)
    for true_label, guessed_label in zip(y_room.tolist(), guess.tolist()):
        matrix[true_label][guessed_label] += 1
    ax.imshow(matrix, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i][j].item()), ha="center", va="center")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
plt.tight_layout()
plt.savefig(os.path.join(results_folder, "confusion_matrix.png"))
plt.close()
print("graphs saved to", results_folder)
