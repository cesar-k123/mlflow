import pandas as pd
from sklearn.model_selection import train_test_split

# 1️⃣ Load data -------------------------------------------------
df = pd.read_csv("wine-ratings.csv")

# 2️⃣ Keep only numeric columns (or drop the target first)
numeric_cols = df.select_dtypes(include="number").columns.tolist()
if "rating" in numeric_cols:
    numeric_cols.remove("rating")          # we’ll use it as y

X = df[numeric_cols]                       # feature matrix
y = df["rating"]                           # target vector

# 3️⃣ Train / test split ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# 4️⃣ Train a model ---------------------------------------------
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
# 5️⃣ Evaluate the model ----------------------------------------
from sklearn.metrics import mean_squared_error, r2_score
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}")

from sklearn.dummy import DummyRegressor

dummy = DummyRegressor(strategy="mean")
dummy.fit(X_train, y_train)
preds_dummy = dummy.predict(X_test)

print("Dummy MSE:", mean_squared_error(y_test, preds_dummy))
print("Dummy R² :", r2_score(y_test, preds_dummy))