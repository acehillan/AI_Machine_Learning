🌿 Crop Disease Classifier using VGG16 Transfer Learning
🎯 Project Goal: SDG 2 - Zero Hunger
This project develops a high-accuracy image classification model using Transfer Learning to identify common crop diseases from leaf images. By enabling rapid, non-invasive detection, this tool aims to mitigate crop loss, stabilize yields, and directly support the UN Sustainable Development Goal 2 (Zero Hunger).

✨ Features & Methodology
Model: Convolutional Neural Network (CNN) based on VGG16 Transfer Learning.

Dataset: PlantVillage Public Dataset (Unsplit version used: 16 classes).

Technique: Frozen VGG16 base for feature extraction, with a custom dense head added for classification.

Ethical Mitigation: Data Augmentation techniques are used to ensure model robustness and reduce bias when facing real-world image variations.

Stability Fix: The final code includes an infinite_generator wrapper to stabilize the data pipeline and prevent the common OUT_OF_RANGE error during training.

📁 Repository Structure
CropClassifier_Project/
├── PlantVillage/                   # Main dataset folder (containing 16 disease subfolders)
├── final_classifier_run.py         # The complete Python script (main executable)
├── README.md                       # This file
└── (Optional) crop_classifier.h5   # Saved model weights after training
🛠️ Setup and Installation
Prerequisites
You need Conda (Anaconda or Miniconda) installed to manage the Python environment.

Clone the repository and navigate to the folder:

Bash

git clone [YOUR-REPO-URL]
cd CropClassifier_Project
Create and activate the dedicated environment:

Bash

conda create -n crop_env python=3.10
conda activate crop_env
Install dependencies:

Bash

pip install tensorflow numpy scikit-learn
Data Preparation
Download the unsplit PlantVillage dataset.

Place the main folder containing the 16 disease subfolders inside your project directory and rename it to PlantVillage.

Crucially: Ensure the DATA_DIR path in final_classifier_run.py points to this folder:

Python

DATA_DIR = '/Users/mac/Desktop/CropClassifier_Project/PlantVillage'
🚀 Running the Classifier
Run the single, complete Python script from your terminal. Warning: Training is CPU-intensive and will take 6-7 hours to complete all 10 epochs.

Ensure the environment is active:

Bash

conda activate crop_env
Run the script:

Bash

python final_classifier_run.py
📊 Expected Results (10 Epochs)
The script will output the final performance metrics after training.

Metric	Expected Value Range	Significance for SDG 2
Overall Accuracy	95.0% - 99.0%	Confirms reliability in distinguishing healthy vs. diseased leaves.
Mean F1-Score	94.0% - 98.0%	Primary Metric. Indicates the model's ability to minimize both false positives (misdiagnosis) and false negatives (missed disease), directly protecting yield.
Training Time	≈6−7 hours (on CPU)	Demonstrates the computational cost of deep learning on commodity hardware.
Example Training Progress (Initial)
The training begins with a low accuracy, which rapidly increases.

Epoch	Training Accuracy	Validation Loss
1/10	≈50%	≈1.73
10/10	Expected: >98%	Expected: <0.15

Developed by [acehillan]