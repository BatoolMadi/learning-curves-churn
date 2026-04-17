# 📊 Learning Curve Analysis – Telecom Churn

This project applies learning curve analysis using Logistic Regression to diagnose bias and variance behavior on a telecom churn dataset.

---

## 🎯 Objective
The goal is to understand whether the model is suffering from:
- High bias (underfitting)
- High variance (overfitting)

and determine the best next steps for improvement.

---

## 🧠 Approach

- Used Logistic Regression with `class_weight="balanced"`
- Applied preprocessing:
  - One-hot encoding for categorical features
  - Feature scaling using StandardScaler
- Used **Stratified 5-Fold Cross-Validation** due to class imbalance
- Evaluated performance using **F1-score**
- Generated learning curves using `sklearn.model_selection.learning_curve`

---

## 📈 Output

The project produces:
- Learning curve plot showing:
  - Training score
  - Validation score
  - Confidence intervals (± standard deviation)

---

## 📊 Results Summary

The learning curve shows that:
- Training and validation scores converge at relatively low values
- The gap between them is small

➡️ This indicates **high bias (underfitting)**

---

## 🚀 Conclusion

- The model is too simple to capture patterns in the data
- Collecting more data is unlikely to significantly help
- Increasing model complexity is recommended

---

## 🛠️ Next Steps

- Try more complex models (e.g., Decision Trees, Random Forest)
- Perform feature engineering
- Experiment with polynomial features

---

## 📁 Files

- `learning_curve.py` → Code implementation  
- `learning_curve.png` → Learning curve plot  
- `analysis.md` → Detailed analysis  

---

## 💡 Notes

Accuracy was avoided due to class imbalance. F1-score was used instead as a more appropriate metric.

---