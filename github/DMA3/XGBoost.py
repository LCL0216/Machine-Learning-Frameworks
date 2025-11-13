import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv('DMA3.csv')

X = data.drop(columns=['Tg'])
y = data['Tg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.214, random_state=142
)

param_grid = {
    'objective': ['reg:squarederror'],
    'max_depth': [4],
    'eta': [0.1],
    'subsample': [0.6, 0.7],
    'colsample_bytree': [0.9, 1],
    'n_estimators': [190],
    'min_child_weight': [3],
    'gamma': [0.5],
    'learning_rate': [0.1]
}

model = xgb.XGBRegressor()

kfold = KFold(n_splits=10, shuffle=True, random_state=150)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='r2',
    cv=kfold,
    verbose=1
)
grid_search.fit(X_train, y_train)

print("Best parameters found:", grid_search.best_params_)
print("Best R² found:", grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred_train = best_model.predict(X_train)
y_pred_test = best_model.predict(X_test)

mae_train = mean_absolute_error(y_train, y_pred_train)
mae_test = mean_absolute_error(y_test, y_pred_test)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

print("Train MAE:", mae_train)
print("Test MAE:", mae_test)
print("Train RMSE:", rmse_train)
print("Test RMSE:", rmse_test)
print("Train R²:", r2_train)
print("Test R²:", r2_test)

plt.figure(figsize=(12, 8))

plt.scatter(
    y_train, y_pred_train,
    color='green', s=60, alpha=0.8, edgecolors='black',
    label='Train Predictions', marker='o'
)

plt.scatter(
    y_test, y_pred_test,
    color='blue', s=60, alpha=0.8, edgecolors='black',
    label='Test Predictions', marker='^'
)

all_y = list(y_train) + list(y_test)
plt.plot(
    [min(all_y), max(all_y)],
    [min(all_y), max(all_y)],
    '--', color='black', linewidth=2, label='Base Line'
)

plt.title('XGBoost', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')

plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})

plt.tight_layout()
plt.show()
