import os
import cv2
import numpy as np

INPUT_DIR = "dataset/inputs"
TARGET_DIR = "dataset/targets"

def load_image_pair(index):
    filenames = sorted(os.listdir(INPUT_DIR))
    name = filenames[index]

    inp = cv2.imread(os.path.join(INPUT_DIR, name))
    tgt = cv2.imread(os.path.join(TARGET_DIR, name))

    inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
    tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)

    inp = cv2.resize(inp, (256, 256))
    tgt = cv2.resize(tgt, (256, 256))

    return inp / 255.0, tgt / 255.0
