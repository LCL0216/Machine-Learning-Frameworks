import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

data = pd.read_csv(r"C:\Users\ADMIN\Desktop\文件夹\机器学习\机器学习\damn\DMA3\DMA3.csv")

X = data.drop(columns=['Tg'])
y = data['Tg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.214, random_state=142
)

model = xgb.XGBRegressor(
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
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent')
shap_values = explainer(X)

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['axes.linewidth'] = 1.2
matplotlib.rcParams['axes.labelweight'] = 'bold'
matplotlib.rcParams['font.weight'] = 'bold'

soft_warmcool = LinearSegmentedColormap.from_list(
    "SoftWarmCool", ["#e6b27e", "#f8f6ed", "#6ca6a3"]
)
bg_color = "#F2EBCF"

plt.figure(figsize=(7, 8))
shap.summary_plot(
    shap_values.values,
    X,
    plot_type="dot",
    alpha=0.9,
    show=False,
    max_display=20
)

fig = plt.gcf()

for ax in fig.axes:
    for coll in ax.collections:
        if hasattr(coll, 'set_cmap'):
            coll.set_cmap(soft_warmcool)

for ax in fig.get_axes():
    ax.patch.set_facecolor(bg_color)
fig.patch.set_facecolor(bg_color)

for ax in fig.get_axes():
    if hasattr(ax, "collections"):
        for coll in ax.collections:
            coll.set_alpha(0.9)

plt.title("SHAP summary plot", fontsize=13, fontweight="bold", pad=8)
plt.xlabel("SHAP value (impact on model output)", fontsize=12, fontweight="bold")
plt.ylabel("Feature value", fontsize=12, fontweight="bold")

cbar = fig.axes[-1]
cbar.set_facecolor(bg_color)
cbar.set_ylabel("Feature value", fontsize=11, fontweight="bold", rotation=270, labelpad=18)

ticks = cbar.get_yticks()
labels = ["Low" if i == 0 else "High" if i == len(ticks)-1 else "" for i in range(len(ticks))]
cbar.set_yticks(ticks)
cbar.set_yticklabels(labels, fontsize=10, fontweight="bold")

plt.subplots_adjust(left=0.32, right=0.88, top=0.95, bottom=0.07)
plt.savefig(
    r"C:\Users\ADMIN\Desktop\SHAP_summary_softwarmcool_forced.tif",
    dpi=600,
    bbox_inches="tight",
    facecolor=bg_color
)
plt.show()
