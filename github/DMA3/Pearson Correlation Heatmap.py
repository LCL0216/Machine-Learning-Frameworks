import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv('DMA4.CSV')

correlation_matrix = data.corr()

bg_color = '#F2EBCF'
soft_cmap = sns.diverging_palette(30, 150, s=60, l=70, as_cmap=True)

plt.figure(figsize=(10, 8))
fig = plt.gcf()
ax = plt.gca()

fig.patch.set_facecolor(bg_color)
ax.set_facecolor(bg_color)

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap=soft_cmap,
    fmt=".2f",
    linewidths=0.4,
    cbar_kws={"shrink": 0.8}
)

plt.title('Pearson Correlation Heatmap', fontsize=14, weight='bold')
plt.tight_layout()
plt.show()
