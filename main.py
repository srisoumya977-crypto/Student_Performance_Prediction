import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def classify_performance(score: float) -> str:
  """Classifies predicted marks into performance tiers."""
  if score >= 85:
    return "Excellent"
  elif score >= 70:
    return "Good"
  elif score >= 50:
    return "Average"
  else:
    return "Needs Improvement"


# Step 5: Load and inspect the dataset
data = pd.read_csv("student_data.csv")
print("--- Dataset Head ---")
print(data.head())
print("\n--- Dataset Info ---")
print(data.info())
print("\n--- Dataset Summary ---")
print(data.describe())

# Step 6: Separate input features (X) and target output (y)
features = ["hours_studied", "attendance", "previous_score", "assignment_score"]
X = data[features]
y = data["final_score"]

# Step 7: Split the dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train the Machine Learning model
model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel training completed!")

# Step 9: Make predictions on the test set
predictions = model.predict(X_test)
print("\nActual Marks:", y_test.values)
print("Predicted Marks:", np.round(predictions, 2))

# Step 10: Evaluate the model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\nMean Absolute Error (MAE): {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# Step 11: Predict a new student's marks & performance category
new_student = pd.DataFrame([[5, 85, 75, 80]], columns=features)
predicted_score = model.predict(new_student)[0]
category = classify_performance(predicted_score)

print(f"\nNew Student Predicted Final Marks: {predicted_score:.2f}")
print(f"Performance Category: {category}")

# Step 12: Visualize predictions
plt.figure(figsize=(6, 4))
plt.scatter(y_test, predictions, color="blue", label="Predictions")
plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
    "r--",
    lw=2,
    label="Ideal Fit",
)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.legend()
plt.tight_layout()
plt.show()