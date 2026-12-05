# Final graph of the project: accuracy vs k.
# This script only reads the result tables of the finished k runs
# (k = 1, 2, 3 and 5) and joins them into one combined table and one
# graph. The graph shows, for each new room, how the accuracy grows
# when the model gets more samples per activity from that room:
# one line for fine-tuning the A1 model, one line for training from
# scratch on the same samples. This is the "cost graph" of the
# project: k is the cost (how much new-room data we must collect and
# label) and accuracy is what we get for it.
#
# Run this file from the main project folder:
#   python Summary/Codes/make_cost_graph.py

import csv
import os

import matplotlib.pyplot as plt

# settings, change these if needed
K_FOLDERS = ["K1", "K2", "K3", "K5"]  # the folders of the finished k runs
ROOMS = ["test_A2", "test_A3"]
ROOM_NAMES = {"test_A2": "A2", "test_A3": "A3"}

# k = 0 means no new-room training at all: the zero-shot accuracy from
# step 1. At k = 0 there is only the one baseline model, so the
# fine-tune and scratch lines both start at this same point, and the
# standard deviation is 0 because it is a single fixed model.
ZERO_SHOT = {"test_A2": 0.0671, "test_A3": 0.1386}

OUTPUT_FOLDER = os.path.join("Summary", "Results")

# read the result table of every k run and collect all the rows
rows = []
for folder in K_FOLDERS:
    csv_path = os.path.join(folder, "Results", "finetune_results.csv")
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append({"room": row["room"], "k": int(row["k"]),
                         "finetune_mean": float(row["finetune_mean"]),
                         "finetune_std": float(row["finetune_std"]),
                         "scratch_mean": float(row["scratch_mean"]),
                         "scratch_std": float(row["scratch_std"])})
    print("read", csv_path)

# add the k = 0 (zero-shot) rows
for room in ROOMS:
    rows.append({"room": room, "k": 0,
                 "finetune_mean": ZERO_SHOT[room], "finetune_std": 0.0,
                 "scratch_mean": ZERO_SHOT[room], "scratch_std": 0.0})

# sort by room first, then by k, and save the combined table
rows.sort(key=lambda r: (r["room"], r["k"]))
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
combined_path = os.path.join(OUTPUT_FOLDER, "combined_results.csv")
with open(combined_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["room", "k", "finetune_mean", "finetune_std",
                                           "scratch_mean", "scratch_std"])
    writer.writeheader()
    writer.writerows(rows)
print("combined table saved to", combined_path)

# make the graph: one panel per room, accuracy on the y-axis,
# k (samples per activity) on the x-axis, error bars are +/- std
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, room in zip(axes, ROOMS):
    room_rows = [r for r in rows if r["room"] == room]
    ks = [r["k"] for r in room_rows]
    ft = [r["finetune_mean"] for r in room_rows]
    ft_std = [r["finetune_std"] for r in room_rows]
    sc = [r["scratch_mean"] for r in room_rows]
    sc_std = [r["scratch_std"] for r in room_rows]
    ax.errorbar(ks, ft, yerr=ft_std, marker="o", capsize=4, label="fine-tune")
    ax.errorbar(ks, sc, yerr=sc_std, marker="s", capsize=4, label="from scratch")
    ax.set_title("Room " + ROOM_NAMES[room])
    ax.set_xlabel("k (samples per activity from the new room)")
    ax.set_ylabel("accuracy")
    ax.set_xticks([0, 1, 2, 3, 5])
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
graph_path = os.path.join(OUTPUT_FOLDER, "accuracy_vs_k.png")
plt.savefig(graph_path)
print("graph saved to", graph_path)
