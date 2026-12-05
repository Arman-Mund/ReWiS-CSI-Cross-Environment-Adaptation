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
K2/
  Codes/     finetune_experiment.py, load_data.py, model.py
  Results/   the k = 2 result files and graphs
K3/
  Codes/     finetune_experiment.py, load_data.py, model.py
  Results/   the k = 3 result files and graphs
K5/
  Codes/     finetune_experiment.py, load_data.py, model.py
  Results/   the k = 5 result files and graphs
Summary/
  Codes/     make_cost_graph.py
  Results/   the combined table of all k values and the final accuracy vs k graph
data/        the downloaded data comes here (not on GitHub, it is big)
```

The k = 1 experiment is one single script, not separate fine-tune and
scratch files, because in every repeat both methods must use the exact
same picked samples — that is what makes the comparison fair. Its
`Results` folder holds the compared results of both methods together.

All the planned k values (1, 2, 3 and 5) are now done, each in its
own folder in the same way. The `Summary` stage reads the result
tables of all the k folders and joins them into the final combined
table and the accuracy vs k graph.

## How to run

First install the needed libraries:

```
pip install -r requirements.txt
```

Run the files from the main folder of the project, in this order:

1. `python Baseline/Codes/download_data.py` — downloads the 512 data files into the `data/` folder.
2. `python Baseline/Codes/train_baseline.py` — trains the CNN on room A1, saves the model, prints the accuracy on A1, A2 and A3, and saves the graphs in `Baseline/Results/`.
3. `python K1/Codes/finetune_experiment.py` — runs the fine-tuning experiment for k = 1. Its results are saved in `K1/Results/`.
4. `python K2/Codes/finetune_experiment.py` — the same experiment for k = 2, results in `K2/Results/`. (Every `finetune_experiment.py` copy has its own `K_VALUE` fixed at the top of the file.)
5. `python K3/Codes/finetune_experiment.py` — the same experiment for k = 3, results in `K3/Results/`.
6. `python K5/Codes/finetune_experiment.py` — the same experiment for k = 5, results in `K5/Results/`.
7. `python Summary/Codes/make_cost_graph.py` — joins the tables of all the k runs into one combined table and makes the final accuracy vs k graph, saved in `Summary/Results/`.

What each code file does:

- `download_data.py` — downloads only the one configuration we need from the shared Drive folder.
- `load_data.py` — reads a `.mat` file, takes log of the values, normalises it and resizes it to 64 x 64 so the CNN can use it.
- `model.py` — a small CNN with 3 convolution blocks and one final layer for the 4 activities.
- `train_baseline.py` — trains the CNN on room A1 and checks how much accuracy drops on A2 and A3.
- `finetune_experiment.py` — for one value of k, fine-tunes the A1 model on k samples per activity of the new room and compares it with a model trained from scratch on the same samples. Both are tested on the remaining samples of that room, and the whole thing is repeated 5 times with different random samples.
- `make_cost_graph.py` — reads the result tables of all the finished k runs and makes the combined table and the final accuracy vs k graph.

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
samples. The k values were run one by one: k = 1, k = 2, k = 3 and k = 5
are all done. Together they give the accuracy vs k graph at the end of
this file, which shows how much new data a new room actually needs.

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

**k = 2** (8 training samples from the new room — 2 per activity, about
4.9% of the room's data; mean of 5 repeats, +/- standard deviation):

| Room | Zero-shot (Step 1) | Fine-tune, k = 2 | From scratch, k = 2 |
|---|---|---|---|
| A2 | 0.067 | 0.730 +/- 0.133 | 0.626 +/- 0.009 |
| A3 | 0.139 | 0.913 +/- 0.086 | 0.480 +/- 0.285 |

In simple words: fine-tuning is again clearly better than training from
scratch on the same samples, in both rooms. On A3 it improves over k = 1
(0.913 against 0.852), but on A2 the k = 2 average (0.730) is lower than
the k = 1 average (0.838): in 4 of the 5 A2 repeats the fine-tuned model
stayed around 0.67 and only one repeat reached 0.968, so with such small
training sets the result still depends a lot on which samples get picked.
Training from scratch on A3 became very unstable at k = 2 (one repeat
fell to 0.044), while the fine-tuned model stayed stable — starting from
the A1 model protects against these bad runs.

Graphs and files for k = 2, saved in `K2/Results/`:

- `k2_comparison.png` — zero-shot, fine-tune and scratch accuracy for A2 and A3
- `k2_repeats.png` — accuracy of every repeat, for both methods and both rooms
- `k2_confusion_matrix_avg.png` — the main confusion graph for k = 2: one averaged confusion matrix for fine-tune and one for scratch (row percentages, averaged over the 5 repeats and both rooms)
- `k2_confusion_matrix.png` — the detailed confusion matrices for k = 2: separate counts for A2 and A3, fine-tune and scratch, added over the 5 repeats
- `k2_results.txt` — the repeat-wise and mean numbers for k = 2, plus both confusion matrices in numbers
- `finetune_results.csv` — the k = 2 rows of the common table

**k = 3** (12 training samples from the new room — 3 per activity, about
7.3% of the room's data; mean of 5 repeats, +/- standard deviation):

| Room | Zero-shot (Step 1) | Fine-tune, k = 3 | From scratch, k = 3 |
|---|---|---|---|
| A2 | 0.067 | 0.670 +/- 0.026 | 0.642 +/- 0.017 |
| A3 | 0.139 | 0.960 +/- 0.032 | 0.761 +/- 0.138 |

In simple words: the two rooms behave very differently at k = 3. On A3,
fine-tuning improves again and reaches 0.960, the best result so far, with
very steady repeats; training from scratch on A3 also recovers to 0.761
after its unstable k = 2 run, but stays clearly below fine-tuning. On A2,
the fine-tune average (0.670) is lower than at k = 2 (0.730) and k = 1
(0.838) — this is stated as it is, nothing is adjusted. This time the A2
repeats are all very close to each other (standard deviation only 0.026),
and the confusion matrix shows the reason: on A2 the fine-tuned model
almost stops predicting "stand" and calls nearly all stand samples "jump"
(over the 5 repeats, 234 of 245 stand samples were predicted as jump and
only 7 as stand), which puts a ceiling of about 0.67 on its accuracy. The
scratch model on A2 has the same stand problem, so this looks like a
stand/jump confusion specific to room A2, not random variation. Fine-tuning
is still slightly better than scratch on A2 (0.670 against 0.642) and
clearly better on A3.

Graphs and files for k = 3, saved in `K3/Results/`:

- `k3_comparison.png` — zero-shot, fine-tune and scratch accuracy for A2 and A3
- `k3_repeats.png` — accuracy of every repeat, for both methods and both rooms
- `k3_confusion_matrix_avg.png` — the main confusion graph for k = 3: one averaged confusion matrix for fine-tune and one for scratch (row percentages, averaged over the 5 repeats and both rooms)
- `k3_confusion_matrix.png` — the detailed confusion matrices for k = 3: separate counts for A2 and A3, fine-tune and scratch, added over the 5 repeats
- `k3_results.txt` — the repeat-wise and mean numbers for k = 3, plus both confusion matrices in numbers
- `finetune_results.csv` — the k = 3 rows of the common table

**k = 5** (20 training samples from the new room — 5 per activity, about
12% of the room's data; mean of 5 repeats, +/- standard deviation):

| Room | Zero-shot (Step 1) | Fine-tune, k = 5 | From scratch, k = 5 |
|---|---|---|---|
| A2 | 0.067 | 0.890 +/- 0.188 | 0.953 +/- 0.019 |
| A3 | 0.139 | 0.953 +/- 0.074 | 0.892 +/- 0.150 |

In simple words: at k = 5 the picture changes again, and it is reported
exactly as it came out. On A3, fine-tuning stays at the same high level
as k = 3 (0.953 against 0.960) and is still better and steadier than
training from scratch (0.892). On A2, fine-tuning recovers strongly to
0.890 — but with a large standard deviation, because one of the five
repeats fell to 0.556 while the other four were all between 0.951 and
0.993. The stand problem that capped A2 at k = 3 is mostly gone at
k = 5: over the 5 repeats, the fine-tuned model now gets 184 of 235
stand samples right (at k = 3 it got only 7 of 245), so with 5 stand samples
per repeat the model can learn the stand activity of room A2 after all.
On A2 the scratch average (0.953) is even higher than the fine-tune
average (0.890) at this k, because the scratch repeats were all steady
(0.924 to 0.972) while fine-tuning had that one bad repeat — so at
k = 5, with 20 samples, training from scratch has caught up on A2. On
both rooms, jump is now the weakest activity in the confusion matrices,
mainly because so few jump samples are left for testing (6 per repeat
in A2, 4 per repeat in A3).

Graphs and files for k = 5, saved in `K5/Results/`:

- `k5_comparison.png` — zero-shot, fine-tune and scratch accuracy for A2 and A3
- `k5_repeats.png` — accuracy of every repeat, for both methods and both rooms
- `k5_confusion_matrix_avg.png` — the main confusion graph for k = 5: one averaged confusion matrix for fine-tune and one for scratch (row percentages, averaged over the 5 repeats and both rooms)
- `k5_confusion_matrix.png` — the detailed confusion matrices for k = 5: separate counts for A2 and A3, fine-tune and scratch, added over the 5 repeats
- `k5_results.txt` — the repeat-wise and mean numbers for k = 5, plus both confusion matrices in numbers
- `finetune_results.csv` — the k = 5 rows of the common table

### Overall Results — Accuracy vs k

All the values together (mean of 5 repeats, +/- standard deviation;
k = 0 is the zero-shot baseline of Step 1, where fine-tune and scratch
are the same single model, so both columns show the same number):

**Room A2**

| k | Samples from the new room | Fine-tune | From scratch |
|---|---|---|---|
| 0 | 0 (0%) | 0.067 +/- 0.000 | 0.067 +/- 0.000 |
| 1 | 4 (about 2.4%) | 0.838 +/- 0.195 | 0.701 +/- 0.227 |
| 2 | 8 (about 4.9%) | 0.730 +/- 0.133 | 0.626 +/- 0.009 |
| 3 | 12 (about 7.3%) | 0.670 +/- 0.026 | 0.642 +/- 0.017 |
| 5 | 20 (about 12%) | 0.890 +/- 0.188 | 0.953 +/- 0.019 |

**Room A3**

| k | Samples from the new room | Fine-tune | From scratch |
|---|---|---|---|
| 0 | 0 (0%) | 0.139 +/- 0.000 | 0.139 +/- 0.000 |
| 1 | 4 (about 2.4%) | 0.852 +/- 0.134 | 0.721 +/- 0.143 |
| 2 | 8 (about 4.9%) | 0.913 +/- 0.086 | 0.480 +/- 0.285 |
| 3 | 12 (about 7.3%) | 0.960 +/- 0.032 | 0.761 +/- 0.138 |
| 5 | 20 (about 12%) | 0.953 +/- 0.074 | 0.892 +/- 0.150 |

The final graph is saved as
[`Summary/Results/accuracy_vs_k.png`](Summary/Results/accuracy_vs_k.png),
and the same numbers in one table as `Summary/Results/combined_results.csv`.

In simple words, the conclusions are:

- Without any new-room data the model is almost useless in a new room
  (0.067 in A2, 0.139 in A3). This is the cross-environment drop.
- Fine-tuning recovers most of the accuracy with very little data. On
  A3 it rises steadily — 0.852 at k = 1, 0.913 at k = 2, 0.960 at
  k = 3 — and stays at that level at k = 5 (0.953). So for a room like
  A3, about 7.3% of the room's data (12 samples, 3 per activity) is
  already enough; collecting more gives almost nothing extra.
- Room A2 does not follow a smooth curve. Its fine-tune average went
  0.838, 0.730, 0.670 and then 0.890 at k = 5. The low point at k = 3
  was caused by one confused pair of activities (stand predicted as
  jump), and at k = 5 that confusion is mostly fixed — but one bad
  repeat out of five still pulled the average down and made the
  standard deviation large. So the cost of a new room is not only the
  average accuracy: at small k the result also varies a lot from one
  sample pick to another.
- Fine-tuning is better than training from scratch at k = 1, 2 and 3
  in both rooms, and the gap is biggest where data is scarcest or
  scratch training is unstable (on A3 at k = 2, scratch fell to 0.480
  while fine-tuning reached 0.913). At k = 5 scratch catches up —
  on A2 its average (0.953) is even above the fine-tune average
  (0.890) — which makes sense: the more new-room data we have, the
  less we need the old room's model. The value of fine-tuning is
  exactly in the low-data region, which is the situation this project
  is about.
- Read as a deployment cost: labelling about 2.4% of a new room's
  data (k = 1) already removes most of the cross-environment drop on
  average, about 7.3% (k = 3) is enough for a full recovery in a room
  like A3, and about 12% (k = 5) also fixes the hardest room and the
  hardest activity pair we saw — with the warning that in a room like
  A2, single runs at small k can still fail, so the average over
  repeats, not one lucky run, is the number to trust.
