import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("student_scores.csv")
print("Dataset:")
print(df.head())
plt.scatter(df["Hours"], df["Score"])
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.show()
X = df[["Hours"]]
y = df["Score"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel Training Completed")
y_pred = model.predict(X_test)
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})
print("\nActual vs Predicted:")
print(comparison)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMean Absolute Error:", mae)
print("R2 Score:", r2)
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.title("Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.show()
hours = [[7]]
prediction = model.predict(hours)
print("\nPredicted Score for 7 study hours:")
print(prediction[0])
import pickle
pickle.dump(model, open("student_model.pkl", "wb"))
print("\nModel Saved Successfully")