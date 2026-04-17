# 1. Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 2. Load your dataset
df = pd.read_csv("data/telecom_churn.csv")
print(df.columns)

# 3. Features & target
X = df.drop(["customer_id", "churned"], axis=1)
y = df["churned"]

# 4. Convert categorical → numeric
X = pd.get_dummies(X, drop_first=True)

# 5. Pipeline (Scaling + Model)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(class_weight="balanced", max_iter=1000))
])

# 6. Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 7. Learning Curve
train_sizes, train_scores, val_scores = learning_curve(
    model,
    X,
    y,
    cv=cv,
    scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 5),
    n_jobs=-1
)

# 8. Mean & Std
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)

val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# 9. Plot
plt.figure(figsize=(8, 6))

plt.plot(train_sizes, train_mean, label="Training Score")
plt.plot(train_sizes, val_mean, label="Validation Score")

plt.fill_between(train_sizes,
                 train_mean - train_std,
                 train_mean + train_std,
                 alpha=0.2)

plt.fill_between(train_sizes,
                 val_mean - val_std,
                 val_mean + val_std,
                 alpha=0.2)

plt.xlabel("Training Set Size")
plt.ylabel("F1 Score")
plt.title("Learning Curve - Logistic Regression")
plt.legend()

# 10. Save plot
plt.savefig("output/learning_curve.png")
