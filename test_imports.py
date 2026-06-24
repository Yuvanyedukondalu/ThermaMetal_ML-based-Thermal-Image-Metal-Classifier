import sys
import time
print("Starting...", flush=True)

print("Importing warnings...", flush=True)
import warnings
warnings.filterwarnings('ignore')

print("Importing cv2...", flush=True)
import cv2

print("Importing torch...", flush=True)
import torch

print("Importing joblib...", flush=True)
import joblib

print("Importing numpy...", flush=True)
import numpy as np

print("Importing torchvision.models...", flush=True)
import torchvision.models as models

print("Importing torch.nn as nn...", flush=True)
import torch.nn as nn

print("Importing matplotlib.pyplot...", flush=True)
import matplotlib.pyplot as plt

print("Loading efficientnet...", flush=True)
model = models.efficientnet_b0(pretrained=True)
print("Loaded efficientnet", flush=True)

print("Loading joblib models...", flush=True)
classifier = joblib.load("models/model.sav")
kmeans = joblib.load("models/kmeans_model.pkl")
classes = np.load("models/class_names.npy")

print("Done with globals. Ready to start flask.", flush=True)
