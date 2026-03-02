# Credit Card Default Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Build](https://img.shields.io/github/workflow/status/<your-username>/<your-repo>/Python%20application?label=Build)
![License](https://img.shields.io/github/license/<your-username>/<your-repo>)

**Credit Card Default Prediction** is a machine learning project developed as part of the **CodeAlpha Internship**. It predicts whether a credit card customer will default next month based on demographic, billing, and payment history data using multiple ML models.

---

## 📂 Project Structure


CodeAlpha_CreditCardDefaultPrediction/
│
├── credit_card_default.py # Main Python script (enhanced)
├── UCI_Credit_Card.csv # Dataset (UCI ML Repository)
├── random_forest_credit_model.pkl # Saved trained Random Forest model
├── top_5_risky_customers.png # Visualization of high-risk customers
└── README.md # Project documentation


---

## 🛠 Technologies & Libraries

- **Python 3.10+**
- **Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`

---

## 📈 Features

1. **Data Preprocessing**
   - Drops irrelevant ID column
   - Separates features & target
   - Scales features for Logistic Regression

2. **Model Training & Evaluation**
   - Models: Logistic Regression, Decision Tree, Random Forest
   - Metrics: Classification Report, Accuracy, ROC-AUC, Confusion Matrix

3. **Feature Importance**
   - Top 10 features identified using Random Forest

4. **Enhanced Features**
   - Saves trained Random Forest model (`random_forest_credit_model.pkl`)
   - Identifies **top 5 high-risk customers**
   - Visualizes top 5 risky customers in a horizontal bar chart
   - Precision-Recall curve for minority class evaluation

---

## 📊 Dataset

- Source: [UCI Credit Card Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- 30,000 rows × 24 columns (demographic info, payment history, bill amounts, target)

---

## 🚀 How to Run

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd CodeAlpha_CreditCardDefaultPrediction

Create a virtual environment:

python -m venv .venv
.venv\Scripts\activate   # Windows
source .venv/bin/activate # Linux/Mac

Install dependencies:

pip install numpy pandas matplotlib seaborn scikit-learn joblib

Run the script:

python credit_card_default.py

Outputs:

Classification reports & ROC-AUC scores

Confusion matrix (Random Forest)

Top 10 feature importances

Top 5 high-risk customers (printed & visualized)

ROC Curve & Precision-Recall Curve

Random Forest model saved

🔍 Insights

Top features affecting default:

PAY_0 (recent payment status)

LIMIT_BAL (credit limit)

AGE

Recent bills (BILL_AMT1, BILL_AMT2, …)

Recent payments (PAY_AMT1, PAY_AMT2, …)

Random Forest is the best performing model

Accuracy: ~81%

ROC-AUC: ~0.76

Top 5 High-Risk Customers:

📌 Future Improvements

Handle class imbalance with SMOTE or undersampling to improve recall for defaults

Hyperparameter tuning for Random Forest

Deploy as a web app for real-time credit risk prediction

📝 Author

 Name: Md. Fojailibne Nur Akhanad
CodeAlpha Internship – Task 1
Email: mdfojaelakhonda@gmail.com

⚖ License

This project is licensed under the MIT License.


---

### ✅ Notes for GitHub:

1. Replace `<your-username>` and `<your-repo>` with your GitHub username and repo name for live **build and license badges**.  
2. After generating the **top 5 risky customer chart** in your script, save it as:

```python
plt.savefig("top_5_risky_customers.png", dpi=300)

Push README.md along with your script, dataset, and visualization for a professional portfolio-ready repo.