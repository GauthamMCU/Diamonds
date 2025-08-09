import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
mydata = pd.read_csv("diamonds.csv")
le =LabelEncoder()
mydata["cut_encoded"] = le.fit_transform(mydata[["cut"]])
mydata["color_encoded"] = le.fit_transform(mydata[["color"]])
mydata["clarity_encoded"] = le.fit_transform(mydata[["clarity"]]) 
x = mydata[["carat","cut_encoded","color_encoded","clarity_encoded","depth","table","x","y","z"]]
y = mydata[["price"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.35)
print(x_train)
print(x_test)
model = knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
acc = accuracy_score(y_test,y_pred)*100
print(round(acc))
joblib.dump(model,"diamond_model.pkl")
print("Training is complete and Model has been created")