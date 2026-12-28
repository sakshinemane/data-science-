
# Practical: Logistic Regression for Spam Email Classification


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


data = pd.read_csv("spambase.csv")


print("First 5 rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)


X = data.iloc[:, :-1]
y = data.iloc[:, -1]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy * 100, "%")


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\nClassification Report:")
print(classification_report(y_test, y_pred))


result = model.predict(X_test.iloc[[0]])

print("\nEmail Classification:")
if result[0] == 1:
    print("Email is Spam")
else:
    print("Email is Not Spam")
