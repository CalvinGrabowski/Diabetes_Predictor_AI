import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

# load Data
train_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")

X_train = train_data.drop("Label", axis=1)
Y_train = train_data["Label"]

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, Y_train)

# split training data into features and labels
X_train = train_data.drop("Label", axis=1)
Y_train = train_data["Label"]

# train model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    max_features="sqrt"
)
model.fit(X_train, Y_train)

# predict on test data
X_test = test_data[X_train.columns]  # keep only feature columns
y_predict = model.predict(X_test)



# Save predictions to csv fail 
output = pd.DataFrame({"ID": range(len(y_predict)), "Target": y_predict})
output.to_csv("prediction.csv", index=False)