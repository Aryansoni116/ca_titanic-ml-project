import pandas as pd
import os

if not os.path.exists("data"):
    os.makedirs("data")

data = {
    "PassengerId": [1, 2, 3, 4, 5, 6, 7, 8],
    "Survived":    [0, 1, 1, 1, 0, 0, 1, 0],
    "Pclass":      [3, 1, 3, 1, 3, 2, 2, 3],
    "Sex":         ["male", "female", "male", "female", "male", "male", "female", "male"],
    "Age":         [22, 38, 26, 35, 28, 30, 19, 40],
    "Fare":        [7.25, 71.28, 7.92, 53.10, 8.05, 13.00, 26.00, 7.75],
    "Embarked":    ["S", "C", "S", "S", "S", "Q", "C", "S"]
}

df = pd.DataFrame(data)
df.to_csv("data/titanic.csv", index=False)
df = pd.read_csv("data/titanic.csv")

print(df.head())
print(df.info())
print(df.describe())

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

print("Preprocessing done")

import matplotlib.pyplot as plt
print(df['Survived'].value_counts())
df['Age'].hist()
plt.title("Age Distribution")
plt.show()
print(df.groupby('Sex')['Survived'].mean())
df['FamilySize'] = 1  

print("Feature engineering done")
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

print("Model trained")
from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))