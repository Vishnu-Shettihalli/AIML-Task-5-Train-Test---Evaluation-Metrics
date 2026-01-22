# Heart Disease Prediction – Train-Test Split & Model Evaluation

## 📌 Objective
The objective of this project is to train a machine learning classification model and evaluate its performance using standard evaluation metrics such as accuracy, precision, recall, and confusion matrix.

This task helps in understanding the importance of train-test split and model evaluation in machine learning workflows.

---

## 📊 Dataset
- **Dataset Name:** Heart Disease Dataset
- **Target Variable:** `target`
  - 0 → No heart disease
  - 1 → Presence of heart disease
- The dataset contains medical attributes such as age, cholesterol, blood pressure, and heart rate.

---

## 🛠 Tools & Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook / VS Code

---

## ⚙️ Project Structure
```
Task-5-Heart-Disease-Evaluation/
│
├── datasets/
│ └── heart.csv
│
├── outputs/
│ ├── metrics.txt
│ ├── confusion_matrix.csv
│ └── summary.csv
│
├── eda_utils.py
├── heart_disease.ipynb
├── README.md
└── Report.txt
```

---

## 🔄 Methodology
1. Loaded the dataset using Pandas
2. Split the data into training (80%) and testing (20%) sets
3. Trained a Logistic Regression model
4. Made predictions on unseen test data
5. Evaluated the model using:
   - Accuracy
   - Precision
   - Recall
   - Confusion Matrix
6. Saved evaluation outputs to files using utility functions

---

## 📈 Model Evaluation Results
- **Accuracy:** 79.51%
- **Precision:** 75.63%
- **Recall:** 87.38%

The confusion matrix shows a low number of false negatives, which is important for medical diagnosis problems.

---

## ✅ Conclusion
The Logistic Regression model performs well in identifying heart disease cases.  
Recall was prioritized due to the medical nature of the problem, ensuring fewer missed disease cases.

This project demonstrates a clear understanding of:
- Train-test split
- Model evaluation
- Confusion matrix interpretation
- Clean and modular ML project structure


