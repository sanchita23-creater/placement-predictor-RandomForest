# =========================
# 1. Import Libraries
# =========================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix


# =========================
# 2. Load Dataset
# =========================

df = pd.read_csv("placement_data.csv")

print(df.head())


# =========================
# 3. Separate Features and Target
# =========================

X = df.drop("Placed", axis=1)
y = df["Placed"]


# =========================
# 4. Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# 5. Logistic Regression
# =========================

lr_model = LogisticRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:", lr_accuracy)


# =========================
# 6. Decision Tree
# =========================

dt_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy:", dt_accuracy)


# =========================
# 7. Random Forest
# =========================

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_accuracy)


# =========================
# 8. Confusion Matrix
# =========================

print("\nRandom Forest Confusion Matrix:")

print(confusion_matrix(y_test, rf_pred))


# =========================
# 9. Feature Importance
# =========================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")

print(importance)

# =========================
# User Input
# =========================

cgpa = float(input("Enter CGPA: "))
aptitude = int(input("Enter Aptitude Score (0-100): "))
communication = int(input("Enter Communication Score (0-10): "))
internships = int(input("Enter Number of Internships: "))
projects = int(input("Enter Number of Projects: "))

student = pd.DataFrame({
    "CGPA": [cgpa],
    "AptitudeScore": [aptitude],
    "Communication": [communication],
    "Internships": [internships],
    "Projects": [projects]
})

prediction = rf_model.predict(student)

if prediction[0] == 1:
    print("\n✅ Student will be PLACED")
else:
    print("\n❌ Student will NOT be placed")