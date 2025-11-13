import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv('DMA3.csv')

X = data.drop(columns=['Tg'])
y = data['Tg']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=180)

param_grid = {
    'max_depth': [1, 2, 3, 4, 5],
    'min_samples_split': [2, 3, 4, 5],
    'min_samples_leaf': [1, 2, 3, 4]
}

dt = DecisionTreeRegressor(random_state=46)

cv = KFold(n_splits=5, shuffle=True, random_state=60)
grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_

best_dt = DecisionTreeRegressor(**best_params, random_state=45)
best_dt.fit(X_train, y_train)

y_train_pred = best_dt.predict(X_train)
y_test_pred = best_dt.predict(X_test)

train_r2 = r2_score(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)

test_r2 = r2_score(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

print("Train R^2:", train_r2)
print("Train RMSE:", train_rmse)
print("Train MAE:", train_mae)
print("\nTest R^2:", test_r2)
print("Test RMSE:", test_rmse)
print("Test MAE:", test_mae)

plt.figure(figsize=(12, 8))

plt.scatter(
    y_train, y_train_pred,
    color='green', s=60, alpha=0.8, edgecolors='black',
    label='Train Predictions', marker='o'
)

plt.scatter(
    y_test, y_test_pred,
    color='blue', s=60, alpha=0.8, edgecolors='black',
    label='Test Predictions', marker='^'
)

all_y = list(y_train) + list(y_test)
plt.plot(
    [min(all_y), max(all_y)],
    [min(all_y), max(all_y)],
    '--', color='black', linewidth=2, label='Base Line'
)

plt.title('Decision Tree', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')

plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})

plt.tight_layout()
plt.show()
