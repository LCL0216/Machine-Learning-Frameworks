import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import xgboost as xgb
from PyALE import ale
import math
import matplotlib

data = pd.read_csv('DMA3.csv')

X = data.drop(columns=['Tg'])
y = data['Tg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.214, random_state=142
)

best_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    max_depth=4,
    eta=0.1,
    subsample=0.6,
    colsample_bytree=1,
    n_estimators=190,
    min_child_weight=3,
    gamma=0.5,
    learning_rate=0.1,
    random_state=42
)
best_model.fit(X_train, y_train)

feature_importances = best_model.get_booster().get_score(importance_type='weight')
importance_df = pd.DataFrame({
    'Feature': list(feature_importances.keys()),
    'Importance': list(feature_importances.values())
}).sort_values(by='Importance', ascending=False)
top_features = importance_df['Feature'].head(15).tolist()

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.labelweight'] = 'bold'
matplotlib.rcParams['font.weight'] = 'bold'
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['axes.linewidth'] = 1.2

bg_color = '#F2EBCF'
line_color = '#3A6EA5'
title_color = '#2E3C4E'

n_features = len(top_features)
n_cols = 3
n_rows = math.ceil(n_features / n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5.5*n_rows))
axes = axes.flatten()

fig.patch.set_facecolor(bg_color)
for ax in axes:
    ax.set_facecolor(bg_color)

for i, feature in enumerate(top_features):
    try:
        ale_eff = ale(
            X=X_train,
            model=best_model,
            feature=[feature],
            grid_size=50,
            include_CI=False,
            fig=fig,
            ax=axes[i]
        )

        for line in axes[i].lines:
            line.set_linestyle('-')
            line.set_linewidth(2.0)
            line.set_color(line_color)
            line.set_alpha(0.9)

        axes[i].set_xlabel(feature, fontsize=11, fontweight='bold')
        axes[i].set_ylabel("Accumulated Local Effect on Tg", fontsize=11, fontweight='bold')
        axes[i].tick_params(axis='x', rotation=30)
        axes[i].grid(False)
    except Exception:
        axes[i].set_visible(False)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
fig.subplots_adjust(hspace=0.9, wspace=0.6)

plt.savefig(
    r"C:\Users\ADMIN\Desktop\ALE_paperstyle_F2EBCF.tif",
    dpi=600,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()

print("ALE plot saved as: ALE_paperstyle_F2EBCF.tif")
