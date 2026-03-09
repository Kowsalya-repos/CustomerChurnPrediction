
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, classification_report
data = pd.read_csv(r"C:\Users\kowsa\OneDrive\Attachments\Desktop\RISE\customer_churn_dataset-testing-master.csv")
print("First 5 Rows of Dataset")
print(data.head())
print("\nDataset Information")
print(data.info())
print("\nMissing Values")
print(data.isnull().sum())
if 'customerID' in data.columns:
    data = data.drop('customerID', axis=1)
if 'TotalCharges' in data.columns:
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data = data.fillna(data.mean(numeric_only=True))
le = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = le.fit_transform(data[column])
plt.figure()
sns.countplot(x='Churn', data=data)
plt.title("Customer Churn Distribution")
plt.show()
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()
X = data.drop("Churn", axis=1)
y = data["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("Model Recall:", recall)
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))


probabilities = model.predict_proba(X_test)

churn_probability = probabilities[:,1]

high_risk_customers = churn_probability > 0.7

print("\nHigh Risk Customers Index")
print(np.where(high_risk_customers))


importance = pd.Series(model.coef_[0], index=X.columns)

plt.figure(figsize=(10,6))
importance.sort_values().plot(kind="barh")
plt.title("Factors Influencing Customer Churn")
plt.show()

print("\nCustomer Churn Prediction Project Completed")
