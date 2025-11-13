import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

df = pd.read_csv('fingerprint_with_Tg.csv')
X = df.drop(columns=['Tg']).values
y = df['Tg'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.28, random_state=144
)

model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.04,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1,
    reg_lambda=0.2,
    objective='reg:squarederror'
)

kf = KFold(n_splits=10, shuffle=True, random_state=42)
cv_results = cross_val_score(model, X_train, y_train, cv=kf, scoring='neg_mean_squared_error')

cv_rmse = np.sqrt(-cv_results)
print(f"Cross-Validation RMSE per fold: {cv_rmse}")
print(f"Mean CV RMSE: {cv_rmse.mean():.3f}")
print(f"Std CV RMSE: {cv_rmse.std():.3f}")

model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

def evaluate(y_true, y_pred, name=""):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name} R²: {r2:.3f} | RMSE: {rmse:.3f} | MAE: {mae:.3f}")
    return r2, rmse, mae

evaluate(y_train, y_train_pred, "Train Set")
evaluate(y_test, y_test_pred, "Test Set")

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

min_val = min(np.min(y_train), np.min(y_test),
              np.min(y_train_pred), np.min(y_test_pred))
max_val = max(np.max(y_train), np.max(y_test),
              np.max(y_train_pred), np.max(y_test_pred))

plt.plot([min_val, max_val], [min_val, max_val],
         'k--', linewidth=2, label='Base Line')

plt.title('XGBoost', fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14, fontweight='bold', fontname='Times New Roman')

plt.legend(prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})

plt.tight_layout()
plt.show()

xgb.plot_importance(
    model,
    importance_type='gain',
    max_num_features=15,
    height=0.4
)
plt.title("Top 15 Feature Importances", fontsize=16, fontweight='bold', fontname='Times New Roman')
plt.tight_layout()
plt.show()
