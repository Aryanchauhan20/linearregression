import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (r2_score, mean_squared_error,
accuracy_score, precision_score, recall_score, f1_score,
confusion_matrix, ConfusionMatrixDisplay)

# Load dataset
df = pd.read_csv(r"C:\Users\Aryan\OneDrive\Downloads\hospital.csv")

# 1. PREPROCESSING

# Handle missing values and encode categorical columns
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    else:
        df[col] = df[col].fillna(df[col].median())

# Change these according to dataset columns
reg_target = 'Billing_Amount'
clf_target = 'Readmitted'

X = df.drop(columns=[reg_target, clf_target])

# 2. LINEAR REGRESSION

y = df[reg_target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nLINEAR REGRESSION")
print("R2 Score:", r2_score(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))

# Linear regression graph
plt.scatter(y_test, pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression")
plt.savefig("linear_regression.png")
plt.close()

# 3. LOGISTIC REGRESSION

y = df[clf_target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, average='weighted', zero_division=0))
print("Recall:", recall_score(y_test, pred, average='weighted', zero_division=0))
print("F1 Score:", f1_score(y_test, pred, average='weighted', zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, pred)
print("Confusion Matrix:\n", cm)

ConfusionMatrixDisplay(confusion_matrix=cm).plot()
plt.title("Logistic Regression")
plt.show()