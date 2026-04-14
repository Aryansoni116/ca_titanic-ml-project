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

df.fillna(df.mean(numeric_only=True), inplace=True)

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'])

print("Improved preprocessing done")
import matplotlib.pyplot as plt


df['Survived'].value_counts().plot(kind='bar')
plt.title("Survival Count")
plt.show()

plt.scatter(df['Age'], df['Survived'])
plt.title("Age vs Survival")
plt.show()

df['Is_Adult'] = df['Age'].apply(lambda x: 1 if x >= 18 else 0)
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(max_depth=3)
model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))