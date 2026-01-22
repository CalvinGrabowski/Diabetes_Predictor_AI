import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier

# load Data
train_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")

X_train = train_data.drop("Label", axis=1)
Y_train = train_data["Label"]



scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train.mean())
X_test_scaled = scaler.transform(test_data)


# train model with a learning tree
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, Y_train)

feature_importance = pd.Series(model.feature_importances_, index=X_train.columns)
top_features = feature_importance.nlargest(10).index  # keep top 10 features
X_train_top = X_train[top_features]
X_test_top = test_data[top_features]

# train model with random forest
# model = RandomForestClassifier(
#     n_estimators=200,
#     max_depth=10,
#     min_samples_split=5,
#     max_features="sqrt"
# )
# model.fit(X_train, Y_train)

# predict on test data
X_test = test_data[X_train.columns]  # keep only feature columns
y_predict = model.predict(X_test)



# Save predictions to csv fail 
output = pd.DataFrame({"ID": range(len(y_predict)), "Target": y_predict})
output.to_csv("prediction.csv", index=False)