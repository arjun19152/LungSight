#  LungSight: Advanced Pneumonia Detection via Deep Ensemble Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![GPU Acceleration](https://img.shields.io/badge/Compute-CUDA-green.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 📌 Project Overview
**LungSight** is a high-performance medical imaging pipeline designed to automate the detection of pneumonia from Chest X-ray (CXR) images. By leveraging a **Triple-Model Ensemble** architecture, the system identifies "Lung Opacity" with high precision, addressing the variance and noise typically found in clinical radiological data.

The project features a full end-to-end pipeline: from automated dataset ingestion and class balancing to multi-model training and an optimized ensemble inference strategy.

---

## 🛠️ Technical Stack & Architecture

### **Core Technologies**
* **Deep Learning:** PyTorch, Torchvision, TIMM (Timm Models)
* **Data Analysis:** Pandas, NumPy, Scikit-Learn
* **Imaging:** PIL (Pillow), Matplotlib
* **Hardware:** CUDA-enabled GPU training (NVIDIA T4)

### **The Ensemble Approach**
To maximize diagnostic reliability, the system aggregates predictions from three state-of-the-art architectures:
1.  **EfficientNet-B0:** Selected for its superior parameter efficiency and feature scaling.
2.  **DenseNet-121:** Utilized for dense feature propagation, which is highly effective for identifying subtle medical patterns.
3.  **ResNet-50:** Provides a robust baseline through deep residual learning.

---

## 🧬 Data Pipeline & Engineering

### **1. Dataset & Preparation**
* **Sourcing:** Automated download via `kagglehub` using the **RSNA Pneumonia Processed Dataset**.
* **Class Balancing:** Addressed significant class imbalance by downsampling to a 1:1 ratio (9,555 samples per class) to prevent model bias.
* **Leakage Prevention:** Employed `GroupShuffleSplit` to ensure that images from the same `patientId` never appear in both training and validation sets.

### **2. Medical-Grade Data Augmentation**
Custom transforms were designed to preserve anatomical integrity while increasing generalization:
* **RandomResizedCrop:** Scale (0.85, 1.0) to simulate varying inhalation depths.
* **ColorJitter:** Targeted brightness and contrast adjustments only, as X-rays lack color saturation/hue.
* **Normalization:** Applied ImageNet-standard mean and standard deviation for transfer learning compatibility.

---

## 📈 Training Logic & Results

The models were trained using an **Adam Optimizer** ($LR=1e-4$) and a **ReduceLROnPlateau** scheduler to fine-tune the learning rate during convergence plateaus.

### **Performance Metrics**
| Metric | Ensemble Result |
| :--- | :--- |
| **Accuracy** | **86.06%** |
| **Precision (Pneumonia)** | **0.93** |
| **Recall (Pneumonia)** | **0.84** |
| **F1-Score (Pneumonia)** | **0.88** |

### **Confusion Matrix**
| | Predicted Normal | Predicted Pneumonia |
| :--- | :---: | :---: |
| **Actual Normal** | 209 | 25 |
| **Actual Pneumonia** | 62 | 328 |

> **Strategic Optimization:** The final inference uses a custom probability threshold of **0.28** to balance sensitivity and specificity for clinical decision support.

---

## 📂 Project Structure
* **🚀 [Access Trained Model Weights (.pt) Here](https://drive.google.com/drive/folders/1-tCKwqK0KfxBvPlsWljgO_wVz4fKPlWi?usp=sharing)**
```text
├── LungSight_Main.ipynb    # Full training & ensemble pipeline
├── efficientnet_b0_best.pt # Optimized weights for EfficientNet
├── densenet121_best.pt     # Optimized weights for DenseNet
├── resnet50_best.pt        # Optimized weights for ResNet
└── README.md               # Documentation
