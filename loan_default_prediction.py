import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Load the loan data
df = pd.read_csv('Task 3 and 4_Loan_Data.csv')

print("Data Overview:")
print(df.head())
print(f"\nData shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.2%}")

# Prepare features and target
features = ['credit_lines_outstanding', 'loan_amt_outstanding', 'total_debt_outstanding', 'income', 'years_employed', 'fico_score']
X = df[features]
y = df['default']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
}

results = {}

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'auc': auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

    print(f"\n{name}:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  AUC: {auc:.3f}")

# Comparative analysis
print("\n" + "="*50)
print("COMPARATIVE ANALYSIS")
print("="*50)

for name, result in results.items():
    print(f"\n{name}:")
    print(f"  Accuracy: {result['accuracy']:.3f}")
    print(f"  AUC: {result['auc']:.3f}")

# Best model based on AUC
best_model_name = max(results, key=lambda x: results[x]['auc'])
best_model = results[best_model_name]['model']

print(f"\nBest model: {best_model_name} (AUC: {results[best_model_name]['auc']:.3f})")

# Function to predict expected loss
def predict_expected_loss(credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding, income, years_employed, fico_score, recovery_rate=0.1):
    """
    Predict the expected loss for a loan based on borrower characteristics.

    Parameters:
    - credit_lines_outstanding: Number of credit lines outstanding
    - loan_amt_outstanding: Current loan amount outstanding
    - total_debt_outstanding: Total debt outstanding
    - income: Borrower income
    - years_employed: Years employed
    - fico_score: FICO credit score
    - recovery_rate: Recovery rate in case of default (default 0.1 = 10%)

    Returns:
    - expected_loss: Expected loss amount
    """
    # Prepare input data
    input_data = pd.DataFrame({
        'credit_lines_outstanding': [credit_lines_outstanding],
        'loan_amt_outstanding': [loan_amt_outstanding],
        'total_debt_outstanding': [total_debt_outstanding],
        'income': [income],
        'years_employed': [years_employed],
        'fico_score': [fico_score]
    })

    # Scale the input
    input_scaled = scaler.transform(input_data)

    # Predict probability of default
    pd_prob = best_model.predict_proba(input_scaled)[0, 1]

    # Calculate expected loss
    expected_loss = pd_prob * loan_amt_outstanding * (1 - recovery_rate)

    return expected_loss, pd_prob

# Example usage
if __name__ == "__main__":
    # Test the function with sample data
    sample_borrower = {
        'credit_lines_outstanding': 2,
        'loan_amt_outstanding': 50000,
        'total_debt_outstanding': 80000,
        'income': 60000,
        'years_employed': 5,
        'fico_score': 650
    }

    expected_loss, pd_prob = predict_expected_loss(**sample_borrower)
    print("\nSample Borrower Expected Loss Calculation:")
    print(f"Probability of Default: {pd_prob:.3f}")
    print(f"Expected Loss: ${expected_loss:.2f}")

print("Data Overview:")
print(df.head())
print(f"\nData shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.2%}")

# Prepare features and target
features = ['income', 'total_loans_outstanding', 'credit_score', 'age']
X = df[features]
y = df['default']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
}

results = {}

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'auc': auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

    print(f"\n{name}:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  AUC: {auc:.3f}")
    print(classification_report(y_test, y_pred))

# Choose the best model (highest AUC)
best_model_name = max(results, key=lambda x: results[x]['auc'])
best_model = results[best_model_name]['model']

print(f"\nBest model: {best_model_name} (AUC: {results[best_model_name]['auc']:.3f})")

# Function to predict expected loss
def predict_expected_loss(income, total_loans_outstanding, credit_score, age, loan_amount, recovery_rate=0.1):
    """
    Predict the expected loss for a loan based on borrower characteristics.

    Parameters:
    - income: borrower's income
    - total_loans_outstanding: total loans outstanding for the borrower
    - credit_score: borrower's credit score
    - age: borrower's age
    - loan_amount: amount of the loan
    - recovery_rate: recovery rate in case of default (default 10%)

    Returns:
    - expected_loss: expected loss on the loan
    - pd: probability of default
    """

    # Prepare input data
    input_data = pd.DataFrame({
        'income': [income],
        'total_loans_outstanding': [total_loans_outstanding],
        'credit_score': [credit_score],
        'age': [age]
    })

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict probability of default
    prob_default = best_model.predict_proba(input_scaled)[0, 1]

    # Calculate expected loss
    expected_loss = prob_default * (1 - recovery_rate) * loan_amount

    return expected_loss, prob_default

# Example usage
if __name__ == "__main__":
    # Example borrower
    example_borrower = {
        'income': 60000,
        'total_loans_outstanding': 150000,
        'credit_score': 700,
        'age': 35,
        'loan_amount': 50000
    }

    el, prob_default = predict_expected_loss(**example_borrower)

    print("\nExample Borrower:")
    print(f"  Income: ${example_borrower['income']:,}")
    print(f"  Total Loans Outstanding: ${example_borrower['total_loans_outstanding']:,}")
    print(f"  Credit Score: {example_borrower['credit_score']}")
    print(f"  Age: {example_borrower['age']}")
    print(f"  Loan Amount: ${example_borrower['loan_amount']:,}")
    print(f"  Probability of Default: {prob_default:.2%}")
    print(f"  Expected Loss: ${el:,.2f}")

    # Comparative analysis
    print("\nModel Comparison:")
    for name, result in results.items():
        print(f"{name}: AUC = {result['auc']:.3f}, Accuracy = {result['accuracy']:.3f}")