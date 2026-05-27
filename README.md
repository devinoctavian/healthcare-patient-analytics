# Healthcare Patient Analytics
Analyzing 55,500 healthcare patient records using clustering and classification techniques to uncover patterns in patient demographics and billing data.

---

## Dataset

- **Source:** [Kaggle — Healthcare Dataset](https://www.kaggle.com/datasets/prasad22/healthcare-dataset)
- **Size:** 55,500 records, 15 features
- **Features:** Age, Gender, Blood Type, Medical Condition, Billing Amount, Admission Type, Medication, Test Results, etc.

---

## Project Structure

```
healthcare-patient-analytics/
├── healthcare_dataset.csv
├── Healthcare Patient Analytics.ipynb
└── README.md
```

---

## Methodology

### 1. Data Preprocessing
- Dropped irrelevant columns: `Name`, `Date of Admission`, `Doctor`, `Hospital`, `Discharge Date`
- Encoded categorical features using `LabelEncoder`
- Scaled numerical features using `StandardScaler`

### 2. Clustering — K-Means
- Segmented patients by **Age** and **Billing Amount**
- Used **Elbow Method** and **Silhouette Score** to determine optimal `k`
- Best result at `k=2` with **Silhouette Score: 0.35**

### 3. Overfitting & Underfitting Analysis
Compared three regression configurations on billing amount prediction:

| Condition | Train R² | Test R² |
|---|---|---|
| Overfitting (Polynomial, degree=3) | 0.000156 | -0.000552 |
| Underfitting (Age only) | 0.000092 | -0.000568 |
| Good Fit (All features) | 0.000228 | -0.000812 |

### 4. Classification — Logistic Regression
- Predicted patient cluster membership from all patient features
- Tuned regularization parameter `C` across `[0.001, 0.01, 0.1, 1, 10, 100]`
- Best performance at **C=10**

### 5. Model Tuning

| C Value | Accuracy |
|---|---|
| 0.001 | 99.74% |
| 0.01 | 99.78% |
| 0.1 | 99.87% |
| 1 | 99.91% |
| **10** | **99.92%** |
| 100 | 99.91% |

### 6. K-Fold Cross Validation

| Method | Mean Accuracy | Std Dev |
|---|---|---|
| Without K-Fold | 99.92% | — |
| K-Fold (K=5) | 99.94% | 0.028% |
| K-Fold (K=10) | 99.96% | 0.035% |

---

## Results

| Metric | Value |
|---|---|
| Clustering Silhouette Score | 0.35 |
| Logistic Regression Accuracy | 99.92% |
| Macro Precision | 1.00 |
| Macro Recall | 1.00 |
| Macro F1-Score | 1.00 |
| K-Fold (K=10) Mean Accuracy | 99.96% |

---

## Tech Stack

- **Language:** Python 3
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Statsmodels
- **Environment:** Jupyter Notebook

---

## How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/devinoctavian/healthcare-patient-analytics.git
   cd healthcare-patient-analytics
   ```

2. Install dependencies
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn statsmodels jupyter
   ```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/prasad22/healthcare-dataset) and rename it to `healthcare_dataset.csv`

4. Load the dataset in Python
   ```python
   import pandas as pd
   
   # Load the dataset
   df = pd.read_csv('dataset-tp2.csv')
   df.head()
   ```

5. Run the notebook
   ```bash
   jupyter notebook Healthcare Patient Analytics.ipynb
   ```
