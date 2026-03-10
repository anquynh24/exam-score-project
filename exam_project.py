import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("C:/Users/nguye/Downloads/StudentPerformanceFactors.csv")
# https://www.kaggle.com/datasets/ayeshaseherr/student-performance?resource=download

print(df.head())

df.info()
df.shape

df.isna().sum()

numeric_cols = ["Hours_Studied","Attendance","Sleep_Hours","Previous_Scores",
                "Physical_Activity","Exam_Score"]

cat_cols = ["Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
    "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Parental_Education_Level",
    "Learning_Disabilities", "Gender", "Distance_from_Home"]

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

print(df.isna().sum())

df[numeric_cols].hist(bins=15, figsize=(15,10))

plt.show()

for col in cat_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x=col)
    plt.title(f"Counts for {col}")
    plt.show()

plt.figure(figsize=(10,7))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="Blues")
plt.title("Correlation Matrix Numerical Variables")
plt.show()

df["Pass"] = (df["Exam_Score"] >= 68).astype(int)

plt.figure(figsize=(6,4))
sns.countplot(data=df, x=df["Pass"])

print(df['Pass'].value_counts(normalize=True))

for col in numeric_cols[:-1]:
    df.boxplot(column=col, by="Pass")
    plt.tight_layout()
    plt.show()

X = df.drop(["Exam_Score", "Pass"], axis = 1)
y = df["Pass"]

X = pd.get_dummies(X, columns = cat_cols, drop_first=True)
print(X)

for col in X.columns:
    value_counts = X[col].value_counts(normalize=True)
    if value_counts.iloc[0] > 0.85:  # If one value is >80%
        print(f"{col}: {value_counts.iloc[0]:.2%} dominant")

cols_to_drop = ['Internet_Access_Yes', 'Learning_Disabilities_Yes']

X_reduced = X.drop(columns=cols_to_drop)

X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(class_weight='balanced', max_iter=500)
model.fit(X_train_scaled, y_train)

import statsmodels.api as sm

X_sm = sm.add_constant(X_train.astype(float))

logit_model = sm.Logit(y_train, X_sm)
result = logit_model.fit()

print(result.summary())

from sklearn.metrics import confusion_matrix, classification_report

y_pred = model.predict(X_test_scaled)

# Check training accuracy
y_train_pred = model.predict(X_train_scaled)
print("Train accuracy:", (y_train_pred == y_train).mean())
print("Test accuracy:", (y_pred == y_test).mean())

print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))

from sklearn.metrics import roc_curve, auc

y_prob = model.predict_proba(X_test_scaled)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

from sklearn.tree import DecisionTreeClassifier, plot_tree

# model
tree_model = DecisionTreeClassifier(
    class_weight='balanced', 
    max_depth=3, 
    min_samples_split=20,
    random_state=42
)
tree_model.fit(X_train, y_train)

# predictions
y_pred = tree_model.predict(X_test)

# accuracy
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Train Accuracy:", tree_model.score(X_train, y_train))

# confusion matrix & report
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ROC curve
y_prob = tree_model.predict_proba(X_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Decision Tree")
plt.legend()
plt.show()

# visualize tree
plt.figure(figsize=(20,10))
plot_tree(tree_model, feature_names=X_reduced.columns, class_names=['Fail', 'Pass'], filled=True)
plt.show()

# feature importance
importances = pd.DataFrame({
    'Feature': X_reduced.columns,
    'Importance': tree_model.feature_importances_
}).sort_values('Importance', ascending=False)
print(importances)