
import joblib
import pandas as pd

offline_data = pd.DataFrame({
    'Brand':["Volkswagen"],
    'Model':[28],
    'Year':[2022],
    'Mileage':[77893],
    'Age':[4],
    'Mileage_per_year':[18756],
    'Condition':[1.0]
})
model = joblib.load("best_model.joblib")

pred = model.predict(offline_data)
print(pred)



