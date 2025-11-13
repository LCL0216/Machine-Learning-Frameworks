import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import pi
from sklearn.ensemble import RandomForestRegressor
import matplotlib

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.linewidth'] = 1.3
plt.rcParams["axes.unicode_minus"] = False

data = pd.read_csv('output.csv')
X = data.drop(columns=['Tg'])
y = data['Tg']

rf = RandomForestRegressor(random_state=42)
rf.fit(X, y)

imps = rf.feature_importances_
imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': imps}).sort_values('Importance', ascending=False)
top20 = imp_df.head(20).copy()
top20['Importance'] = top20['Importance'] / top20['Importance'].max()

r_min = 0.35
top20['r_plot'] = r_min + (1 - r_min) * top20['Importance']

labels_num = [str(i + 1) for i in range(len(top20))]
vals = top20['r_plot'].tolist()
vals_loop = vals + vals[:1]
angles = [i / float(len(labels_num)) * 2 * pi for i in range(len(labels_num))]
angles_loop = angles + angles[:1]

fig = plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)

ax.plot(angles_loop, vals_loop, color='#2E4372', linewidth=3, label='Feature Importance')
ax.fill(angles_loop, vals_loop, color='#6FB1FC', alpha=0.45)

ax.scatter(angles, vals, color='#1A2138', s=85, edgecolor='white', zorder=5)

ax.set_xticks([])
ax.set_yticklabels([])

ax.set_ylim(0, 1.05)

for ang, num in zip(angles, labels_num):
    ax.text(
        ang, 1.14, num,
        fontsize=14,
        fontweight='bold',
        color='#1A1A1A',
        ha='center',
        va='center'
    )

ax.spines['polar'].set_color('#2C3E50')
ax.spines['polar'].set_linewidth(1.3)
ax.grid(color='#2C3E50', linestyle='--', linewidth=0.5, alpha=0.5)

ax.set_title(
    'Feature Importance Radar Chart (Top 20, Normalized & Lifted)',
    fontsize=18,
    fontweight='bold',
    pad=30,
    color='#1A1A1A'
)

text_box = "Feature Index\n\n"
for i, feat in enumerate(top20['Feature'], 1):
    text_box += f"{i:>2}. {feat}\n"

plt.text(
    1.13, 1.03, text_box,
    transform=ax.transAxes,
    fontsize=18,
    fontweight='bold',
    va='top',
    ha='left',
    color='#2C3E50',
    bbox=dict(
        boxstyle='round,pad=0.6',
        facecolor='white',
        edgecolor='black',
        alpha=0.85
    )
)

plt.tight_layout()
plt.show()
