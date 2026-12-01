# PRACTICAL 2 — Regression Techniques

## Aim
To study and implement a regression technique for predicting a continuous numerical value.

## Description / Theory
Regression is a supervised machine-learning method used to predict numerical outcomes. Linear Regression models the relationship between an input variable and a target using a best-fit straight line. The model is trained on study-hours and marks data, then evaluated using MAE, MSE, RMSE, and R².

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Simple regression: predict marks from study hours
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([35, 40, 50, 55, 65, 70, 75, 85, 90, 95])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Regression Technique: Linear Regression")
print("Actual values:", y_test)
print("Predicted values:", np.round(y_pred, 2))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("MSE:", round(mean_squared_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

plt.scatter(X, y, label="Actual data")
line_x = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(line_x, model.predict(line_x), label="Regression line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear Regression")
plt.legend()
plt.tight_layout()
plt.show()
```

## Output
Representative output:

```text
Regression Technique: Linear Regression
Actual values: (two test-set values)
Predicted values: numerical predictions
MAE, MSE, RMSE and R2 Score: calculated by the program
A scatter plot with a fitted regression line is displayed.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
The Linear Regression model learns the relationship between study hours and marks and predicts marks for unseen test data.
