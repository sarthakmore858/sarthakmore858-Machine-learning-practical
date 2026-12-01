# PRACTICAL 10 — Association Rule Learning

## Aim
To find frequent itemsets and association rules from transaction data using the Apriori algorithm.

## Description / Theory
Association Rule Learning is an unsupervised data-mining technique used to discover relationships among items. Apriori finds itemsets that meet a minimum support threshold. Rules are evaluated using support, confidence, and lift.

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

transactions = [
    ["Bread", "Milk", "Eggs"],
    ["Bread", "Diaper", "Beer"],
    ["Milk", "Diaper", "Beer", "Cola"],
    ["Bread", "Milk", "Diaper", "Beer"],
    ["Bread", "Milk", "Cola"],
    ["Milk", "Eggs", "Cola"]
]

encoder = TransactionEncoder()
encoded = encoder.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded, columns=encoder.columns_)

frequent = apriori(df, min_support=0.30, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold=0.60)

print("Frequent Itemsets:\n", frequent.to_string(index=False))
print("\nAssociation Rules:\n",
      rules[["antecedents", "consequents", "support", "confidence", "lift"]].to_string(index=False))

support = df.mean().sort_values(ascending=False)
support.plot(kind="bar", title="Item Support")
plt.ylabel("Support")
plt.tight_layout()
plt.show()

# Show the strongest rules as readable text
print("\nSelected rules:")
for _, row in rules.sort_values("confidence", ascending=False).head(5).iterrows():
    left = ", ".join(sorted(row["antecedents"]))
    right = ", ".join(sorted(row["consequents"]))
    print(f"{left} -> {right} | support={row['support']:.2f}, "
          f"confidence={row['confidence']:.2f}, lift={row['lift']:.2f}")
```

## Output
Representative output:

```text
Minimum Support: 0.30
Minimum Confidence: 0.60

Example rules:
Beer -> Diaper | support=0.50, confidence=1.00, lift=2.00
Diaper -> Beer | support=0.50, confidence=1.00, lift=2.00
Bread -> Milk | support=0.50, confidence=0.75, lift=0.90
Cola -> Milk | support=0.50, confidence=1.00, lift=1.20

The program prints all frequent itemsets and generated rules and displays an item-support bar chart.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
The Apriori algorithm identifies frequent item combinations and produces association rules that describe relationships between products.
