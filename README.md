# Person Segmentation and Counting (U-Net + Connected Components)

## Overview
This project explores automatic person segmentation and people counting in images using deep learning and classical image processing.

Two approaches were evaluated:
1. Custom U-Net trained from scratch using the Pascal VOC 2012 dataset.
2. Pre-trained DeepLabV3+ (ResNet34) using transfer learning.

After segmentation, a BFS connected component labeling algorithm is applied to estimate the number of people in the image.

## Problem
Counting people in images is a common computer vision task with applications in:
- Sports analytics
- Crowd monitoring
- Surveillance systems
- Smart environments

## Approach 1: Custom U-Net (Training)
A custom U-Net model was implemented and trained using the Pascal VOC dataset.

Script used:

treinar_unet.py


This script is provided for study and experimentation purposes.

## Approach 2: Pre-trained Model (Main Solution)

Main script:

pretreinada.py


Steps:
1. Segment people  
2. Generate binary mask  
3. Apply BFS  
4. Count individuals  

## How to Run

Requirements:
- Python 3.8+
- Virtual environment recommended

Install:
```bash
pip install torch torchvision numpy opencv-python matplotlib scipy pillow segmentation-models-pytorch albumentations

Run:

python pretreinada.py

Change image path in code before running.

Technologies

Python

PyTorch

segmentation_models_pytorch

NumPy

OpenCV

Pillow

Albumentations

Matplotlib

Limitations

Close individuals may merge

Depends on segmentation quality

Training requires compute

Author

Gabriel de Oliveira Barbosa
Computer Science Student – PUC Minas
AWS Certified Solutions Architect – Associate
English (C1)
