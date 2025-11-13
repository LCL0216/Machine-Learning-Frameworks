import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

df = pd.read_csv('fingerprint_with_Tg.csv')
X = df.drop(columns=['Tg']).values
y = df['Tg'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.21, random_state=144
)

svr_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svr', SVR(C=140, epsilon=0.2, gamma='scale'))
])

cv_scores = cross_val_score(
    svr_pipe, X_train, y_train,
    cv=5, scoring='neg_mean_squared_error', n_jobs=-1
)

print(f"CV Mean MSE: {cv_scores.mean():.3f} | Std: {cv_scores.std():.3f}")

svr_pipe.fit(X_train, y_train)

y_train_pred = svr_pipe.predict(X_train)
y_test_pred = svr_pipe.predict(X_test)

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
         '--', color='black', linewidth=2, label='Base Line')

plt.title('SVR', fontsize=16,
          fontweight='bold', fontname='Times New Roman')
plt.xlabel('Actual Tg', fontsize=14,
           fontweight='bold', fontname='Times New Roman')
plt.ylabel('Predicted Tg', fontsize=14,
           fontweight='bold', fontname='Times New Roman')

plt.legend(prop={'family': 'Times New Roman',
                 'weight': 'bold', 'size': 12})

plt.tight_layout()
plt.show()
