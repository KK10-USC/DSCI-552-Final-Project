# DSCI-552-Final-Project
By: Krish Kalawadia
USC ID: 4532974788 

The final project for DSCI 552
Project Goal: Transfer Learning for Image Classification
Repo contains:
  - the completed jupyter notebook file


Data:
  - Both directories for the data are stored locally on the pc and the paths come from the file location


Notes:
- Took forever to run, accidentally cleared all outputs, was not able to run all code before submitting, please run again if necessary. 
- Please make sure the libraries for this code are installed, before running
- In jupyter notebook, used the Python(Tensorflow) kernel


- libraries:
import os
import cv2
import zipfile
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers,models, optimizers, regularizers
from tensorflow.keras.applications import MobileNetV2, ResNet50,ResNet101,EfficientNetB0,VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from PIL import Image
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score
