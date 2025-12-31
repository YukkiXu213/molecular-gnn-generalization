# 🧪 GNN-based Molecular Property Prediction

This repository implements an end-to-end pipeline for **molecular property prediction** using **Graph Neural Networks (GNNs)**, with an emphasis on **robust evaluation and generalization to unseen chemical scaffolds**.

The project compares **GNN-based models (GCN, GIN)** against **classical ligand-based baselines (Morgan fingerprints)** on the ESOL solubility prediction task, highlighting how **evaluation protocols (random vs scaffold split)** significantly affect reported performance.

---

## 📌 Key Features

- End-to-end molecular ML workflow:
  - SMILES → molecular graphs (RDKit)
  - Graph Neural Network training (PyTorch Geometric)
  - Classical fingerprint baselines
- Evaluation under **random split** and **scaffold split**
- Implemented models:
  - GCN, GIN
  - Morgan fingerprint + Ridge / Random Forest
- Full experiment logging:
  - Training curves
  - Validation metrics
  - Test predictions and scatter plots

---

## 🧬 Dataset

- **ESOL (Delaney) dataset**
  - Task: Aqueous solubility prediction (logS)
  - Size: 1,128 molecules
  - Input: SMILES strings
  - Target: Measured log solubility

---

## 🧠 Models

### Graph Neural Networks
- **GCN (Graph Convolutional Network)**
- **GIN (Graph Isomorphism Network)**

Molecules are represented as graphs:
- Nodes: atoms with chemical features
- Edges: bonds with bond features

### Classical Baselines
- **Morgan fingerprints** (radius-based circular fingerprints)
- Models:
  - Ridge Regression
  - Random Forest

Morgan fingerprints serve as a **strong ligand-based baseline**, making the comparison with GNNs meaningful.

---

## 📊 Evaluation Protocols

### Random Split
- Randomly splits molecules into train / validation / test
- Often yields optimistic performance estimates

### Scaffold Split
- Uses Bemis–Murcko scaffolds
- Forces generalization to unseen chemical backbones
- More realistic for drug discovery scenarios

> **Key observation:**  
> Performance degrades substantially under scaffold split, underscoring the importance of evaluation design.

---

## 📁 Project Structure

```text
gnn-mol-property/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── src/
│   ├── data/
│   ├── models/
│   ├── utils/
│   ├── train.py
│   └── eval.py
├── scripts/
│   ├── preprocess.py
│   └── plot_run.py
├── outputs/
│   ├── runs/
│   └── figures/
└── README.md
```

---

## 🛠 Environment Setup

### Requirements
- Python ≥ 3.9
- PyTorch
- PyTorch Geometric
- RDKit
- scikit-learn
- pandas
- matplotlib

> **Note (macOS users):**  
> You may need to set:
> `KMP_DUPLICATE_LIB_OK=TRUE`

---

## 🚀 Reproducibility & Usage

### 1️⃣ Preprocess the dataset

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python scripts/preprocess.py
```

---

### 2️⃣ Train a GNN model

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python src/train.py \
  --model gin \
  --split_json data/splits/esol_scaffold_split.json \
  --epochs 120 \
  --num_layers 4
```

---

### 3️⃣ Train Morgan fingerprint baselines

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python src/models/fp_baseline.py \
  --model rf \
  --split_json data/splits/esol_scaffold_split.json
```

---

### 4️⃣ Visualize results

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python scripts/plot_run.py \
  --run_dir outputs/runs/<run_name>
```

---

## ✨ Motivation

This project explores how **representation learning and evaluation design interact in molecular machine learning**, with the broader goal of building **scientifically meaningful and generalizable models for drug discovery**.

## Results (ESOL, regression)

| Split | Model | Test RMSE | Test MAE |
|------:|-------|----------:|---------:|
| Random | GCN | 0.8245 | 0.6160 |
| Random | GIN | 0.7672 | 0.6039 |
| Scaffold | GIN | 1.1498 | 0.8884 |
| Scaffold | Morgan FP + Ridge | 1.9728 | 1.5404 |
| Scaffold | Morgan FP + RandomForest | 1.7821 | 1.3551 |

**Note:** Scaffold split is substantially harder than random split because train/val/test are separated by Bemis–Murcko scaffolds (more realistic “new chemistry” generalization).