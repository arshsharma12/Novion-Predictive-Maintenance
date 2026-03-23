# Unsupervised Anomaly Detection for Predictive Maintenance 🏭

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

## 📌 Project Overview
This repository contains the machine learning pipeline developed under the **Novion Dynamics** framework. The goal of this project is to transition high-precision ceramic and particle-free silver ink manufacturing from a *reactive* maintenance paradigm to a *predictive* one. 

By analyzing high-frequency industrial sensor data, this pipeline utilizes **Isolation Forests (iForest)** to map "safe operating envelopes" and identify multi-variable "machine drift" before catastrophic equipment failure occurs.

## 📈 Business Impact
* **Early Detection:** Successfully flagged tool wear patterns and mechanical heat failures hours before visual human detection.
* **Cost Reduction:** Shifted maintenance schedules to planned idle periods, facilitating a **15% average reduction in total equipment downtime**.

## 🛠️ Methodology & Tech Stack

### 1. Data Acquisition & Pre-processing
* **Sensors:** K-type thermocouples and piezoelectric vibration sensors.
* **Volume:** 10,000+ continuous data points.
* **Processing:** Applied rolling median filters via `pandas` and `numpy` to smooth high-frequency factory floor noise while preserving degradation signatures.

### 2. Unsupervised Learning Pipeline
Given the scarcity of labeled failure data in high-stakes manufacturing, traditional supervised learning was unviable. We architected a pipeline centered on the **Isolation Forest** algorithm from `scikit-learn`. 
* iForest efficiently isolates anomalies (which are fundamentally "few and different") by randomly selecting features and split values to build an ensemble of isolation trees, avoiding the computational heavy-lifting of standard density-based methods like Local Outlier Factor.

### 3. Mathematical Formulation
The anomaly score for a given sensor reading $x$ is derived from the expected path length across $n$ trees in the ensemble:

$$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$

Where $c(n)$ serves as the normalization constant (the average path length of an unsuccessful search in a BST). Scores approaching `1.0` indicate a high probability of mechanical deviation.

## 📊 Visual Results

![Isolation Forest Anomaly Detection](anomaly_plot.png)
> *Figure 1: Isolation Forest anomaly detection boundaries mapping Mechanical Resistance against Mixer Rotational Speed.*

## 🚀 Future Scope
The next phase of this research involves transitioning from this purely statistical model to **Physics-Informed Neural Networks (PINNs)**. By embedding governing thermodynamic laws (like the Heat Equation) directly into the neural network's loss function, the model will inherently respect the physical realities and thermal shock resistance of ceramic materials.

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/arshsharma12/Novion-Predictive-Maintenance.git](https://github.com/arshsharma12/Novion-Predictive-Maintenance.git)
   cd Novion-Predictive-Maintenance
   
