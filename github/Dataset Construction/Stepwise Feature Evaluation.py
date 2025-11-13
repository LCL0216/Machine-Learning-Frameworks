import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from matplotlib import cm
from scipy import stats
from matplotlib.colors import Normalize

data = pd.read_csv('output.csv')

X = data.drop(columns=['Tg'])
y = data['Tg']

rf = RandomForestRegressor(random_state=42)

rmse_mean_list = []
ci_low_list = []
ci_high_list = []
feature_list = []
num_features = min(X.shape[1], 27)
n_repeats = 10

for i in range(1, num_features + 1):
    rmses = []
    for seed in range(n_repeats):
        X_train, X_test, y_train, y_test = train_test_split(
            X.iloc[:, :i], y, test_size=0.2, random_state=seed
        )
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        rmses.append(rmse)

    mean_rmse = np.mean(rmses)
    std_rmse = np.std(rmses, ddof=1)
    t_value = stats.t.ppf(1 - 0.05/2, df=n_repeats - 1)
    ci_half_width = t_value * std_rmse / np.sqrt(n_repeats)
    
    rmse_mean_list.append(mean_rmse)
    ci_low_list.append(mean_rmse - ci_half_width)
    ci_high_list.append(mean_rmse + ci_half_width)
    feature_list.append(i)

plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.5,
    'font.family': 'Times New Roman'
})

fig, ax = plt.subplots(figsize=(10, 6))

norm = Normalize(vmin=min(rmse_mean_list), vmax=max(rmse_mean_list))
cmap = cm.plasma
colors = cmap(norm(rmse_mean_list))

ax.plot(feature_list, rmse_mean_list, color='black', linewidth=1.5, alpha=0.5, zorder=1)

ax.fill_between(feature_list, ci_low_list, ci_high_list,
                color='gray', alpha=0.25, label='95% Confidence Interval', zorder=0)

sc = ax.scatter(feature_list, rmse_mean_list, c=rmse_mean_list, cmap=cmap,
                s=120, edgecolors='k', linewidths=0.8, marker='*', zorder=5)

cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('RMSE Value', fontsize=12)
cbar.ax.tick_params(labelsize=10)

ax.set_xlabel('Number of Features', fontsize=14, fontweight='bold')
ax.set_ylabel('RMSE', fontsize=14, fontweight='bold')
ax.set_title('RMSE vs Number of Features (95% Confidence Interval)', fontsize=16, fontweight='bold')

ax.set_facecolor('#f9f9f9')
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.4)
    spine.set_color('black')

ax.grid(False)
plt.tight_layout()
plt.show()
