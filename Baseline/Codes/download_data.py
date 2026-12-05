# This file downloads the data we need from Google Drive.
# We only download one part of the ReWiS dataset, the m1c1_PCA_test_80 folder.
# The full dataset is about 60 GB because of the raw files, we do not need those.
# Our part is 512 files and about 217 MB.
#
# Run this file once. If it stops in between, run it again,
# files which are already downloaded are skipped.
#
# Run this file from the main project folder:
#   python Baseline/Codes/download_data.py

import os

import gdown
import requests
from gdown.download_folder import _parse_embedded_folder_view, _GoogleDriveFile

ROOT_ID = "11jLRUp7WBp96vtw8Yn5Rz0zballdSsu6"  # the main ReWiS folder on Drive
FOLDERS_TO_OPEN = ["Formatted_data_frames", "solved", "m1c1_PCA_test_80"]

HERE = os.path.dirname(__file__)
# the data folder is in the main project folder, two levels up from this file
SAVE_FOLDER = os.path.join(HERE, "..", "..", "data", "m1c1_PCA_test_80")

session = requests.Session()


def get_children(folder_id):
    # Drive does not give a direct list, gdown reads the folder page for us
    # this returns a list of (id, name, type) for everything inside the folder
    _, children = _parse_embedded_folder_view(sess=session, folder_id=folder_id, verify=True, timeout=60)
    return children


def open_folder(parent_id, name):
    # find one folder by name inside another folder, and return its id
    for child_id, child_name, child_type in get_children(parent_id):
        if child_name == name and child_type == _GoogleDriveFile.TYPE_FOLDER:
            return child_id
    print("folder not found:", name)


def collect_files(folder_id, sub_path, file_list):
    # go inside every subfolder and note down all the files with their path
    for child_id, child_name, child_type in get_children(folder_id):
        if child_type == _GoogleDriveFile.TYPE_FOLDER:
            collect_files(child_id, os.path.join(sub_path, child_name), file_list)
        else:
            file_list.append((child_id, sub_path, child_name))


# first reach the m1c1_PCA_test_80 folder, one level at a time
folder_id = ROOT_ID
for name in FOLDERS_TO_OPEN:
    folder_id = open_folder(folder_id, name)
    print("opened folder:", name)

# collect all files inside it
files = []
collect_files(folder_id, "", files)
print("total files to download:", len(files))

# download the files one by one
done = 0
for file_id, sub_path, file_name in files:
    save_path = os.path.join(SAVE_FOLDER, sub_path, file_name)
    # our files are around 430 KB, a smaller file means the download had failed before
    if os.path.exists(save_path) and os.path.getsize(save_path) > 100000:
        done += 1
        continue
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    gdown.download(id=file_id, output=save_path, quiet=True)
    done += 1
    if done % 50 == 0:
        print("done:", done, "/", len(files))

print("finished. files downloaded in data/m1c1_PCA_test_80")
