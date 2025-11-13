import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


data = pd.read_csv('DMA4.csv')


X = data.drop(columns=['Tg'])
y = data['Tg']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.28, random_state=190)


param_grid = {
    'kernel': ['rbf'],
    'C': [100],
    'gamma': ['scale', 'auto'],
    'epsilon': [1, 0.2, 0.1, 0.6, 0.7, 0.8, 0.9]
}


svr = SVR()


grid_search = GridSearchCV(
    estimator=svr,
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)


best_params = grid_search.best_params_


best_svr = SVR(**best_params)
best_svr.fit(X_train, y_train)


y_pred_train = best_svr.predict(X_train)
y_pred_test = best_svr.predict(X_test)


r2_train = r2_score(y_train, y_pred_train)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)


r2_test = r2_score(y_test, y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)


print("Train R^2:", r2_train)
print("Train RMSE:", rmse_train)
print("Train MAE:", mae_train)

print("Test R^2:", r2_test)
print("Test RMSE:", rmse_test)
print("Test MAE:", mae_test)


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
    '--', color='black', label='Base Line'
)


plt.title('SVR', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')


plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})



plt.show()
