import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import math

traindata = pd.read_csv("train_energy_data.csv")
testdata = pd.read_csv("test_energy_data.csv")

le_bt = LabelEncoder()
traindata["Building Type_encoded"] = le_bt.fit_transform(traindata["Building Type"])
testdata["Building Type_encoded"] = le_bt.transform(testdata["Building Type"])

le_dw = LabelEncoder()
traindata["Day of Week_encoded"] = le_dw.fit_transform(traindata["Day of Week"])
testdata["Day of Week_encoded"] = le_dw.transform(testdata["Day of Week"])

x_train = traindata[["Building Type_encoded", "Square Footage", "Number of Occupants", "Appliances Used", "Average Temperature", "Day of Week_encoded"]]
y_train = traindata["Energy Consumption"]

x_test = testdata[["Building Type_encoded", "Square Footage", "Number of Occupants", "Appliances Used", "Average Temperature", "Day of Week_encoded"]]
y_test = testdata["Energy Consumption"]

model = knn.KNeighborsRegressor(n_neighbors=2)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error =", mse)
print("Root Mean Squared Error =", rmse)
print("R² Score =", r2)


joblib.dump(model, "energy_model.pkl")
print("Training has completed and model is generated")

