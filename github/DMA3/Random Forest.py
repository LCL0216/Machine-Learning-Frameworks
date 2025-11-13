import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv('DMA3.csv')

X = data.drop(columns=['Tg'])
y = data['Tg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=180
)

param_grid = {
    'n_estimators': [150],
    'max_features': [7],
    'max_depth': [6],
    'min_samples_split': [2],
    'min_samples_leaf': [1]
}

rf = RandomForestRegressor(random_state=42)

cv = KFold(n_splits=10, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_

best_rf = RandomForestRegressor(**best_params, random_state=42)
best_rf.fit(X_train, y_train)

y_pred = best_rf.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

y_train_pred = best_rf.predict(X_train)

r2_train = r2_score(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
mae_train = mean_absolute_error(y_train, y_train_pred)

print("Training Set:")
print("R^2:", r2_train)
print("RMSE:", rmse_train)
print("MAE:", mae_train)

print("\nTest Set:")
print("R^2:", r2)
print("RMSE:", rmse)
print("MAE:", mae)

plt.figure(figsize=(12, 8))

plt.scatter(
    y_train, y_train_pred,
    color='green', s=60, alpha=0.8, edgecolors='black',
    label='Train Predictions', marker='o'
)

plt.scatter(
    y_test, y_pred,
    color='blue', s=60, alpha=0.8, edgecolors='black',
    label='Test Predictions', marker='^'
)

all_y = list(y_train) + list(y_test)
plt.plot(
    [min(all_y), max(all_y)],
    [min(all_y), max(all_y)],
    '--', color='black', linewidth=2, label='Base Line'
)

plt.title('Random Forest', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')

plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})

plt.tight_layout()
plt.show()
