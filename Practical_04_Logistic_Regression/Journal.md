# PRACTICAL 4 — Logistic Regression

## Aim
To implement Logistic Regression for classification and evaluate it using a confusion matrix, accuracy, precision, recall, and F1-score.

## Description / Theory
Logistic Regression is a supervised classification algorithm. It estimates the probability of a class and assigns a predicted label. This practical uses the breast-cancer dataset and standardises features before training.

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Malignant", "Benign"], cmap="Blues"
)
plt.title("Practical 4 - Logistic Regression")
plt.tight_layout()
plt.show()
```

## Output
Representative output:

```text
Confusion Matrix: printed by the program
Accuracy: calculated by program
Precision: calculated by program
Recall: calculated by program
F1 Score: calculated by program
A confusion-matrix graph is displayed.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
The Logistic Regression model classifies the test records and its performance is measured using classification metrics.
