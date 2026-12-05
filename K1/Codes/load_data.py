# This file loads the CSI data from the .mat files and cleans it.
# Every sample is one .mat file. It has one matrix called cfm_data (242 x 242).

import os
import glob

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat

# the 4 activities, in this order everywhere in the project
CLASSES = ["empty", "jump", "stand", "walk"]

# the data folder is in the main project folder, two levels up from this file
DATA_FOLDER = os.path.join(os.path.dirname(__file__), "..", "..", "data", "m1c1_PCA_test_80")


def load_one_file(path):
    # load one sample and clean it, returns a 1 x 64 x 64 tensor
    data = loadmat(path)["cfm_data"]
    data = np.log10(np.abs(data) + 1)  # values are very large, so we take log to bring them to a small range
    data = (data - data.mean()) / data.std()  # make mean 0 and std 1, so all samples are on the same scale
    data = torch.tensor(data, dtype=torch.float32)
    data = data.view(1, 1, 242, 242)
    data = F.adaptive_avg_pool2d(data, (64, 64))  # shrink 242 x 242 to 64 x 64, full size is too heavy for the CPU
    return data[0]


def load_room(room):
    # load all samples of one room, for example load_room("train_A1")
    # returns data (X) and labels (y). label is the position of the class in CLASSES
    all_data = []
    all_labels = []
    for i, class_name in enumerate(CLASSES):
        folder = os.path.join(DATA_FOLDER, room, class_name)
        files = sorted(glob.glob(os.path.join(folder, "*.mat")))
        for file in files:
            all_data.append(load_one_file(file))
            all_labels.append(i)
        print(room, class_name, ":", len(files), "samples")
    X = torch.stack(all_data)
    y = torch.tensor(all_labels)
    return X, y
