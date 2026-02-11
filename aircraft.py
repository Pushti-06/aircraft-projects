import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
cols = ['engine_id','cycle'] + [f'op_setting_{i}' for i in range(1,4)] + [f'sensor_{i}' for i in range(1,22)]
data = pd.read_csv('train_FD001.txt', sep=' ', header=None)
data = data.iloc[:,:26]
data.columns = cols

# Calculate RUL
max_cycle = data.groupby('engine_id')['cycle'].max().reset_index()
max_cycle.columns = ['engine_id','max_cycle']
data = data.merge(max_cycle, on='engine_id')
data['RUL'] = data['max_cycle'] - data['cycle']
data = data.drop(['max_cycle'], axis=1)

# Feature selection (use sensor columns only)
# Create rolling mean features (window = 5 cycles)
for sensor in [col for col in data.columns if 'sensor' in col]:
    data[f'{sensor}_rolling_mean'] = data.groupby('engine_id')[sensor].transform(lambda x: x.rolling(5, min_periods=1).mean())

features = [col for col in data.columns if 'sensor' in col]
X = data[features]
y = data['RUL']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42
)
model.fit(X_train,y_train)
from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)

print("Linear Regression RMSE:", lr_rmse)
print("Linear Regression R2:", lr_r2)


# Predict
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test,y_pred))
r2 = r2_score(y_test,y_pred)

print("RMSE:", rmse)
print("R2 Score:", r2)
import matplotlib.pyplot as plt

importances = model.feature_importances_
indices = np.argsort(importances)[-10:]

plt.figure()
plt.title("Top 10 Important Sensors")
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), [features[i] for i in indices])
plt.xlabel("Importance Score")
plt.show()
engine_example = data[data['engine_id'] == 1]

plt.figure()
plt.plot(engine_example['cycle'], engine_example['RUL'])
plt.title("Engine 1 Degradation Curve")
plt.xlabel("Cycle")
plt.ylabel("Remaining Useful Life")
plt.show()
