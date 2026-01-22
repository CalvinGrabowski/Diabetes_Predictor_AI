import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# load Data
train_data = pd.read_csv("data/test.csv")
test_data = pd.read_csv("data/train.csv")

# split training data into features and labels
X_train = train_data.drop("Label", axis=1)
Y_train = train_data["Label"]

# train model
model = RandomForestClassifier()
model.fit(X_train, Y_train)

# predict on test data
y_predict = model.predict(test_data)


# Save predictions to csv fail 
output = pd.DataFrame({"ID": range(len(y_predict)), "Target": y_predict})
output.to_csv("prediction.csv", index=False)