
# House Price Prediction Using Linear Regression


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = pd.read_csv("HousingData.csv")

print(data.head())


data = data.fillna(data.mean())


X = data.drop("MEDV", axis=1)
y = data["MEDV"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


predictions = model.predict(X_test)

print("\nActual Prices:")
print(y_test.head())

print("\nPredicted Prices:")
print(predictions[:5])


mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMean Squared Error:", mse)
print("R2 Score:", r2)


plt.scatter(y_test, predictions)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("House Price Prediction")

plt.show()
