import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression




df=pd.read_csv("placement.csv")

# wo we see three columns are good but we need to remove the first name is unnamed

print(df.isnull().sum())
df=df.drop(columns=["Unnamed: 0"])


# first do train test split

X=df.drop('placement',axis=1)
Y=df["placement"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

# now add standard scaler on X_train, X_test

scaler=StandardScaler()

X_train_scaler=scaler.fit_transform(X_train)
X_test_scaler=scaler.transform(X_test)

print(df.head())


# now train the model
lr=LogisticRegression()

lr.fit(X_train_scaler,Y_train)

# check prediction
# y_predict=lr.predict(X_test_scaler)

# print(y_predict)



new_data=np.array([[6.8,200.0]])
new_data_scaler=scaler.transform(new_data)
prediction_value=lr.predict(new_data_scaler)

mapping={0:"No",1:"Yes"}

result=mapping[prediction_value[0]]
print(result)


joblib.dump(lr,"Logistic_regression_model.pkl")
joblib.dump(scaler,"features_scaler.pkl")


