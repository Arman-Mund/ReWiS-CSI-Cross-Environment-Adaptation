# Cross-Environment Adaptation for Wi-Fi CSI-Based Human Activity Recognition

B.Tech final year project by Arman Mund, IIIT Bhubaneswar.

Wi-Fi signals get disturbed when a person moves in a room, and this disturbance
is recorded in the Channel State Information (CSI). A model can learn to recognise
activities from CSI, but it mostly learns the room it was trained in. When the same
model is used in a new room, its accuracy drops badly. In this project I measure
how much new data from the new room is actually needed to fix this, by fine-tuning
the model with only a few samples per activity and comparing it with a model
trained from scratch on the same few samples.

## Dataset

I am using the ReWiS dataset, which was collected and shared by the authors of
the paper given below. I am using only one configuration of it:

- Configuration: `m1c1_PCA_test_80` (1 receiver, 1 antenna, 80 MHz)
- Rooms: A1, A2 and A3 (three different indoor environments)
- Activities (4): empty, jump, stand, walk
- Total samples: 512 (A1: 182, A2: 164, A3: 166)
- Every sample is one `.mat` file with a 242 x 242 matrix named `cfm_data`

Dataset link: https://drive.google.com/drive/folders/11jLRUp7WBp96vtw8Yn5Rz0zballdSsu6?usp=sharing

Credit for the dataset and the original work:

> N. Bahadori, J. Ashdown and F. Restuccia, "ReWiS: Reliable Wi-Fi Sensing
> Through Few-Shot Multi-Antenna Multi-Receiver CSI Learning",
> IEEE WoWMoM 2022.

This project is not a re-implementation of that paper. Their method is few-shot
learning (Prototypical Networks). My project uses a simple CNN and studies
fine-tuning with limited data, which their paper does not do.

## Repo structure

The repo is organised by stage. Every stage has its own `Codes` folder
(the code of that stage) and its own `Results` folder (the model, tables
and graphs that stage produced), so nothing gets mixed up.

```
Baseline/
  Codes/     download_data.py, load_data.py, model.py, train_baseline.py
  Results/   the trained A1 model, its result files and graphs
K1/
  Codes/     finetune_experiment.py, load_data.py, model.py
  Results/   the k = 1 result files and graphs
data/        the downloaded data comes here (not on GitHub, it is big)
```

The k = 1 experiment is one single script, not separate fine-tune and
scratch files, because in every repeat both methods must use the exact
same picked samples — that is what makes the comparison fair. Its
`Results` folder holds the compared results of both methods together.

The next values will get their own folders in the same way:
`K2/`, `K3/` and `K5/`.

## How to run

First install the needed libraries:

```
pip install -r requirements.txt
```

Run the files from the main folder of the project, in this order:

1. `python Baseline/Codes/download_data.py` — downloads the 512 data files into the `data/` folder.
2. `python Baseline/Codes/train_baseline.py` — trains the CNN on room A1, saves the model, prints the accuracy on A1, A2 and A3, and saves the graphs in `Baseline/Results/`.
3. `python K1/Codes/finetune_experiment.py` — runs the fine-tuning experiment for one value of k (set by `K_VALUE` at the top of the file, right now k = 1). Its results are saved in `K1/Results/`.

What each code file does:

- `download_data.py` — downloads only the one configuration we need from the shared Drive folder.
- `load_data.py` — reads a `.mat` file, takes log of the values, normalises it and resizes it to 64 x 64 so the CNN can use it.
- `model.py` — a small CNN with 3 convolution blocks and one final layer for the 4 activities.
- `train_baseline.py` — trains the CNN on room A1 and checks how much accuracy drops on A2 and A3.
- `finetune_experiment.py` — for one value of k, fine-tunes the A1 model on k samples per activity of the new room and compares it with a model trained from scratch on the same samples. Both are tested on the remaining samples of that room, and the whole thing is repeated 5 times with different random samples.

## Results

### Step 1 — Baseline (model trained on room A1 only, 40 epochs)

| Room | Accuracy |
|---|---|
| A1 (validation, same room) | 1.000 |
| A2 (new room, no training on it) | 0.067 |
| A3 (new room, no training on it) | 0.139 |

In simple words: the model learns room A1 almost perfectly, but in a new room
its accuracy falls to almost zero. This shows the model had mostly learned
room A1 itself, not only the activities. Fixing this drop with a small amount
of new-room data is the next step of the project.

Graphs saved in `Baseline/Results/`:

- `training_curve.png` — train and validation accuracy for all 40 epochs
- `room_accuracy.png` — accuracy in the three rooms, side by side
- `confusion_matrix.png` — which activities get mixed up in each room

The epoch-wise numbers are in `Baseline/Results/training_log.txt` and the
three main accuracies are in `Baseline/Results/baseline_results.txt`.

### Step 2 — Fine-tuning with a few samples of the new room

In this step the A1 model is fine-tuned with only k samples per activity from
the new room, and compared with a model trained from scratch on the same few
samples. The k values are run one by one: k = 1 is done, k = 2, 3, 5 will
follow. Together they will give the accuracy vs k graph, which shows how much
new data a new room actually needs.

**k = 1** (only 4 training samples from the new room — 1 per activity, about
2.4% of the room's data; mean of 5 repeats, +/- standard deviation):

| Room | Zero-shot (Step 1) | Fine-tune, k = 1 | From scratch, k = 1 |
|---|---|---|---|
| A2 | 0.067 | 0.838 +/- 0.195 | 0.701 +/- 0.227 |
| A3 | 0.139 | 0.852 +/- 0.134 | 0.721 +/- 0.143 |

In simple words: with just 1 sample per activity from the new room, accuracy
jumps from almost zero to about 0.84-0.85 by fine-tuning, so a very small
amount of new-room data already fixes most of the drop. Fine-tuning is also
better than training from scratch on the same 4 samples, which shows the A1
training was useful. But the repeats vary a lot (the standard deviation is
large), because with only 1 sample per activity, which sample gets picked
matters a lot — this is clear in the repeats graph.

Graphs and files for k = 1, saved in `K1/Results/`:

- `k1_comparison.png` — zero-shot, fine-tune and scratch accuracy for A2 and A3
- `k1_repeats.png` — accuracy of every repeat, for both methods and both rooms
- `k1_confusion_matrix_avg.png` — the main confusion graph for k = 1: one averaged confusion matrix for fine-tune and one for scratch (row percentages, averaged over the 5 repeats and both rooms)
- `k1_confusion_matrix.png` — the detailed confusion matrices for k = 1: separate counts for A2 and A3, fine-tune and scratch, added over the 5 repeats
- `k1_results.txt` — the repeat-wise and mean numbers for k = 1, plus both confusion matrices in numbers
- `finetune_results.csv` — the common table where every k value will be added
