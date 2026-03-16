import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# Load dataset using full path
data = pd.read_csv(r"C:\Users\yerol\OneDrive\Desktop\Preeti-Intership\day 27\car_data.csv")

print(data.head())

# Features
X = data[['Year','Kms_Driven','Owner']]

# Target
y = data['Selling_Price']

# Model
model = DecisionTreeRegressor()
model.fit(X, y)

# Prediction
prediction = model.predict([[2020,30000,0]])

print("Predicted Car Price:", prediction[0])