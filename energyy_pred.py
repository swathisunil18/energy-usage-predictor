import joblib

model = joblib.load("energy_model.pkl")

bt = float(input("Enter the Building Type (encoded number): "))
sf = float(input("Enter the Square Footage: "))
no = float(input("Enter the Number of Occupants: "))
au = float(input("Enter the Appliances Used: "))
at = float(input("Enter the Average Temperature: "))
dw = float(input("Enter the Day of Week (encoded number): "))

res = model.predict([[bt, sf, no, au, at, dw]])

print("Predicted Energy Consumption:", res[0])

    #Residential,24563,15,4,28.52,Weekday