# Fiber Detection and Classification using Transformer-based Architecture

This repository contains the official implementation for the research paper on leveraging Transformer architectures and Mutual Information-based feature selection to enhance the accuracy of fiber detection and classification systems.

## 1. Methodology
The proposed framework consists of two main stages:
* **Feature Selection:** We utilize **Mutual Information (MI)** to identify the most significant features from the raw data. In our experiments, the top 25 features (including SNR, P1, P2, Position, P3, etc.) were selected to reduce dimensionality and improve model robustness.
* **Transformer Model:** A custom deep learning model built with **PyTorch**, utilizing `TransformerEncoderLayer`. The model is configured with `norm_first=True` to stabilize the training process of the self-attention mechanism.

## 2. Experimental Results
The model was trained for 100 epochs and demonstrated superior performance:
* **Validation Accuracy:** Consistently reached **94.6% - 95.8%**.
* **Training Loss:** Decreased from 0.76 to below 0.05, showing excellent convergence.
* **Efficiency:** The model maintains high accuracy while being optimized for real-time intelligent system applications.

## 3. Repository Structure
* `main.ipynb`: The primary Jupyter Notebook containing data preprocessing, feature importance ranking, model architecture, training loops, and evaluation metrics.
* `README.md`: Project documentation.

## 4. Getting Started

### Prerequisites
Ensure you have the following libraries installed:
```bash
pip install torch numpy pandas scikit-learn matplotlib

```

### Running the Experiment

1. Clone the repository:

```bash
git clone [https://github.com/MyTaeyeon/fiber-detection.git](https://github.com/MyTaeyeon/fiber-detection.git)
cd fiber-detection

```


2. Open `main.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
3. Update the dataset path in the data loading section.
4. Run all cells to reproduce the results and visualizations reported in the paper.

## 5. Contact
For any questions regarding the code or the paper, please open an issue in this repository.