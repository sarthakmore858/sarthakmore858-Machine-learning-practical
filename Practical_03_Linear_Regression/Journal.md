# PRACTICAL 3 — Linear Regression

## Aim
To implement Linear Regression and evaluate the model using MAE, MSE, RMSE, and R².

## Description / Theory
Linear Regression is a supervised learning algorithm used to predict continuous values. It fits a line that minimises the sum of squared prediction errors. The diabetes dataset is used, with one feature selected for prediction.

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = load_diabetes()
X = data.data[:, [2]]
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Actual values:", y_test[:5])
print("Predicted values:", np.round(y_pred[:5], 2))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("MSE:", round(mean_squared_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Practical 3 - Linear Regression")
plt.tight_layout()
plt.show()
```

## Output
Representative output:

```text
Actual values: first five test target values printed
Predicted values: first five model predictions printed
MAE: calculated by program
MSE: calculated by program
RMSE: calculated by program
R2 Score: calculated by program
A graph of actual versus predicted values is displayed.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
The Linear Regression model was trained and evaluated using regression metrics.
