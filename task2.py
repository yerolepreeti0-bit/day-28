import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# Load dataset
data = pd.read_csv("car data.csv")

# Features
X = data[['Year', 'Present_Price', 'Kms_Driven']]

# Target
y = data['Selling_Price']

# Model
model = DecisionTreeRegressor(max_depth=3)

# Train model
model.fit(X, y)

# New car data for prediction
new_car = pd.DataFrame([[2020, 5.0, 30000]],
                       columns=['Year', 'Present_Price', 'Kms_Driven'])

# Predict price
prediction = model.predict(new_car)

print("Predicted Car Selling Price:", prediction[0])