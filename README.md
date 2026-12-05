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

## Folder structure

```
download_data.py        downloads the data from Google Drive
load_data.py            loads the .mat files and cleans them
model.py                the CNN model
train_baseline.py       trains the model on room A1 and tests it on A2 and A3
data/                   the downloaded data comes here (not on GitHub, it is big)
results/                saved model, result tables and graphs come here
```

## How to run

First install the needed libraries:

```
pip install -r requirements.txt
```

Then run the files in this order:

1. `python download_data.py` — downloads the 512 data files into the `data/` folder.
2. `python train_baseline.py` — trains the CNN on room A1, saves the model, prints the accuracy on A1, A2 and A3, and saves the graphs in `results/`.

What each code file does:

- `download_data.py` — downloads only the one configuration we need from the shared Drive folder.
- `load_data.py` — reads a `.mat` file, takes log of the values, normalises it and resizes it to 64 x 64 so the CNN can use it.
- `model.py` — a small CNN with 3 convolution blocks and one final layer for the 4 activities.
- `train_baseline.py` — trains the CNN on room A1 and checks how much accuracy drops on A2 and A3.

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

Graphs saved in `results/`:

- `training_curve.png` — train and validation accuracy for all 40 epochs
- `room_accuracy.png` — accuracy in the three rooms, side by side
- `confusion_matrix.png` — which activities get mixed up in each room

The epoch-wise numbers are in `results/training_log.txt` and the three main
accuracies are in `results/baseline_results.txt`.

### Step 2 — Fine-tuning (next)

In the next step the A1 model will be fine-tuned with only a few samples per
activity (k = 1, 2, 3, 5) from the new room, and compared with a model trained
from scratch on the same few samples. That will give the accuracy vs k graph,
which shows how much new data a new room actually needs.
