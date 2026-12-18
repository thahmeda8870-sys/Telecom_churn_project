# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# %%
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(data.shape)
print(data.head())
print(data.info())

# %%
print("Missing Values:")
print(data.isnull().sum())

print("Duplicate Rows:")
print(data.duplicated().sum())

data = data.drop_duplicates()

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data = data.dropna()

print("After Cleaning:")
print(data.isnull().sum())
print(data.shape)

# %%
import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.head())

# %%
X = df.drop('Churn', axis=1)

y = df['Churn']

X_encoded = pd.get_dummies(X, drop_first=True)

print(X_encoded.head())

# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# %%
X = df.drop(["Churn", "customerID"], axis=1)

y = df["Churn"].map({"Yes": 1, "No": 0})

X_encoded = pd.get_dummies(X, drop_first=True, dtype=int)

print(X_encoded.head())

# %%
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("Scaling completed")

# %%
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

print(model)

# %%
model.fit(X_train, y_train)

print("Model training completed")

# %%
y_pred = model.predict(X_test)

print(y_pred)

# %%
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")

# %%
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

# %%
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)

# %%
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# %%



