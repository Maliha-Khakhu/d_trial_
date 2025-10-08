import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

#Load the dataset
data = "Diabetes_cleaned_data.csv"
df = pd.read_csv(data)

#Split the dataset into X and y
X = df.drop('Outcome',axis = 1)
y = df['Outcome']

#Train the model
model = RandomForestClassifier()
model.fit(X,y)

#Save the model
joblib.dump(model,'diabetes_app.pkl_n')
print("The model is saved successfully")