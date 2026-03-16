import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = pd.read_csv("diabetes.csv")

# Show columns
print("Columns:", data.columns)

# Features (Input)
X = data[['Glucose', 'BMI', 'Age']]

# Target (Output)
y = data['Outcome']

# Create model
model = DecisionTreeClassifier(max_depth=3)

# Train model
model.fit(X, y)

# New patient data (example)
new_patient = pd.DataFrame([[120, 28.5, 35]], columns=['Glucose', 'BMI', 'Age'])

# Predict
prediction = model.predict(new_patient)

# Result
if prediction[0] == 1:
    print("Result: Diabetic")
else:
    print("Result: Not Diabetic")