<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:1E3A8A,100:2563EB&height=170&section=header&text=Ship%20Detection&fontSize=42&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=Satellite%20Imagery%20Object%20Detection%20with%20Deep%20Learning&descAlignY=62&descSize=16" width="100%" alt="Ship Detection Banner" />

<a href="https://github.com/Ayushkumr1/Ship-detection">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3000&pause=1000&color=58A6FF&center=true&vCenter=true&width=640&lines=98.1%25+Test+Accuracy+with+ResNet+Transfer+Learning;96.6%25+Test+Accuracy+with+Custom+4-Layer+CNN;Sliding-Window+%2B+NMS+Detection+on+Satellite+Scenes" alt="Typing SVG" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow/Keras" />
  <img src="https://img.shields.io/badge/Test%20Accuracy-98.1%25-238636?style=flat-square" alt="Test Accuracy 98.1%" />
  <img src="https://img.shields.io/badge/Dataset-ShipsNet%20(4,000%20imgs)-1F6FEB?style=flat-square" alt="ShipsNet" />
  <img src="https://img.shields.io/badge/Domain-Computer%20Vision-6E40C9?style=flat-square" alt="Computer Vision" />

  <a href="https://ayushkumr1.github.io/Ship-detection/"><img src="https://img.shields.io/badge/Live%20Interactive%20Demo-GitHub%20Pages-238636?style=flat-square&logo=githubpages&logoColor=white" alt="Live Interactive Demo" /></a>
</p>

</div>

---

## Project Overview

A deep learning computer vision project for detecting ships in **satellite and aerial imagery**. Two architectures are implemented, compared, and extended to full-scene detection via a **sliding-window + Non-Maximum Suppression (NMS)** pipeline:

1. **Custom CNN (from scratch)** — 4 convolutional blocks with MaxPooling, Dropout regularization, and Dense layers.
2. **ResNet Transfer Learning** — Residual skip connections with Batch Normalization for deeper representation learning.

---

## Model Benchmark Results

| Model | Train Accuracy | Test Accuracy | Validation Loss | Key Architecture Details |
| :--- | :---: | :---: | :---: | :--- |
| **Custom CNN (Scratch)** | `~94.6%` | **`96.6%`** | `0.1028` | 4 Conv + MaxPooling + Dropout + Dense |
| **ResNet (Transfer Learning)** | `~97.0%` | **`98.1%`** | **`0.0419`** | Residual skip connections + Batch Normalization |

---

## Dataset (`ShipsNet`)

| Property | Value |
| :--- | :--- |
| **Total Images** | `4,000` (`80 × 80` px RGB) |
| **Ship / Non-Ship Split** | `3,000` Ship · `1,000` Non-Ship (`3:1` imbalance) |
| **Data Split** | `60%` Train · `20%` Validation · `20%` Test |
| **Augmentation** | Rotation (`25°`), W/H shifts (`10%`), shear (`20%`), zoom (`20%`), horizontal flip |

---

## Detection Pipeline & Techniques

- **Preprocessing:** Pixel normalization (`/ 255`), stratified `60/20/20` split, one-hot encoding
- **Training:** `Adam` optimizer, categorical cross-entropy loss, learning-rate scheduling, early stopping
- **Scene Inference:** Sliding window (`80×80` patches) → confidence filter (`0.90` threshold) → **Non-Maximum Suppression (NMS)** to remove duplicate bounding boxes
- **Diagnostics:** RGB channel analysis, pixel intensity histograms, training/val curves, confusion matrices, and bounding-box scene overlays

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square)
![Pillow](https://img.shields.io/badge/Pillow%20(PIL)-3776AB?style=flat-square)
![imgaug](https://img.shields.io/badge/imgaug-4B5563?style=flat-square)

---

## Project Structure

```text
Ship-detection/
├── Scratch CNN.ipynb          # Custom 4-layer CNN implementation
├── Transfer_Learning.ipynb    # ResNet transfer learning & evaluation
├── shipsnet/                  # ShipsNet image dataset
├── scenes/                    # Full satellite scene images
└── README.md
```

---

## Getting Started

```bash
git clone https://github.com/Ayushkumr1/Ship-detection.git
cd Ship-detection
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow imgaug jupyter
jupyter notebook
```

1. Run `Scratch CNN.ipynb` to train and evaluate the baseline CNN.
2. Run `Transfer_Learning.ipynb` to train the ResNet model and run sliding-window ship detection on `scenes/`.

---

## License & Author

Open source for educational purposes — built by **[Ayush Kumar](https://github.com/Ayushkumr1)**.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,100:0D1117&height=100&section=footer" width="100%" alt="Footer Wave" />
