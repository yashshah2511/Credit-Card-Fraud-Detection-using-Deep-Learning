# Credit Card Fraud Detection using Deep Learning

## Overview

This project implements a deep learning model to detect credit card fraud using TensorFlow/Keras. The model addresses the challenge of highly imbalanced datasets in fraud detection by employing techniques like SMOTE oversampling and a carefully designed neural network architecture.

## Objective

The primary goal is to develop an accurate binary classification model that can distinguish between legitimate and fraudulent credit card transactions. Given the extreme class imbalance (frauds represent only 0.172% of transactions), the project focuses on:

- Building a robust neural network architecture
- Handling class imbalance through oversampling
- Achieving high recall for fraud detection while maintaining reasonable precision
- Optimizing model performance using regularization techniques

## Dataset

**Source:** [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

**Description:**
- Contains credit card transactions from European cardholders in September 2013
- 284,807 transactions over 2 days
- 492 fraudulent transactions (0.172% of total)
- Features: 28 anonymized principal components (V1-V28), Time, and Amount
- Target: Class (0 = legitimate, 1 = fraudulent)

**Challenges:**
- Extreme class imbalance
- Anonymized features (PCA transformed)
- Real-world temporal data

## Architecture

The neural network employs a multi-layer perceptron with the following architecture:

```
Input (30 features)
    ↓
Dense(192) + ReLU + L2(0.001) + BatchNorm + Dropout(0.2)
    ↓
Dense(160) + SELU + L2(0.001) + Dropout(0.2)
    ↓
Dense(128) + SELU + L2(0.001) + Dropout(0.1)
    ↓
Dense(64) + SELU + L2(0.001) + BatchNorm + Dropout(0.1)
    ↓
Dense(1) + Sigmoid
```

**Key Features:**
- **Activation Functions:** ReLU for first layer, SELU for hidden layers
- **Regularization:** L2 weight decay (0.001), Dropout (0.1-0.2), Batch Normalization
- **Optimization:** Adam optimizer with learning rate 0.001
- **Loss Function:** Binary Cross-Entropy
- **Metrics:** Accuracy, Precision, Recall

## Installation & Setup

### Prerequisites
- Python 3.7+
- Jupyter Notebook or JupyterLab
- Kaggle account (for dataset download)

### Dependencies

Install all required packages using pip:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install pandas numpy scikit-learn tensorflow keras-tuner imbalanced-learn matplotlib seaborn
```

### Dataset Setup

1. Visit the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Download `creditcard.csv`
3. Place the file in your project directory
4. Update the file path in the notebook if necessary

**Note:** The dataset is quite large (~150MB). Ensure you have sufficient disk space.

## Usage

### Running the Notebook

1. **Clone/Download** this repository
2. **Install dependencies** as described above
3. **Download the dataset** from Kaggle
4. **Open the notebook:**
   ```bash
   jupyter notebook jupyter_files/assignment1_task7_(1).ipynb
   ```
5. **Execute cells sequentially**

### Pipeline Overview

The notebook follows this workflow:

1. **Data Loading & Exploration**
   - Load creditcard.csv
   - Analyze class distribution
   - Basic statistical analysis

2. **Preprocessing**
   - Train/test split (80/20, stratified)
   - SMOTE oversampling on training data
   - Standard scaling

3. **Model Building**
   - Define neural network architecture
   - Compile with appropriate optimizer and metrics

4. **Training**
   - Train for 25 epochs with batch size 1024
   - 20% validation split
   - Monitor training history

5. **Evaluation**
   - Predict on test set
   - Generate classification report
   - Analyze confusion matrix

## Results & Performance

*(Results will be populated after running the notebook)*

The model is evaluated using:
- **Precision:** True Positives / (True Positives + False Positives)
- **Recall:** True Positives / (True Positives + False Negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **Accuracy:** Overall correct predictions

Given the imbalanced nature, **recall** is particularly important for fraud detection to minimize missed fraudulent transactions.

### Visualizations

![Model Performance Visualization](images/image.png)

*Figure: Model evaluation metrics and performance visualization*

## Key Insights

- **SMOTE Effectiveness:** Oversampling helps balance the classes for better training
- **Regularization Importance:** L2, dropout, and batch norm prevent overfitting
- **Architecture Choices:** Deeper networks with appropriate activations improve performance
- **Evaluation Metrics:** Focus on recall and precision rather than accuracy alone

## Future Improvements

- Hyperparameter tuning with Keras Tuner
- Experiment with different architectures (CNN, RNN for sequential patterns)
- Feature engineering on Time and Amount columns
- Ensemble methods
- Cost-sensitive learning (different misclassification costs)

## Contributing

This is an academic assignment project. For educational purposes only.

## License

The dataset is provided by Kaggle under their terms of use. The code in this repository is for educational purposes.

## Acknowledgments

- Dataset provided by ULB Machine Learning Group
- TensorFlow/Keras for deep learning framework
- Scikit-learn and imbalanced-learn for preprocessing tools

---

**Author:** Yash Shah  
**Course:** Deep Learning  
**Date:** April 2026