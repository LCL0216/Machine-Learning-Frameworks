import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import matplotlib

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.titlesize'] = 14
matplotlib.rcParams['axes.labelsize'] = 13
matplotlib.rcParams['xtick.labelsize'] = 11
matplotlib.rcParams['ytick.labelsize'] = 11
matplotlib.rcParams['lines.linewidth'] = 0.5
matplotlib.rcParams['legend.frameon'] = True
matplotlib.rcParams['legend.framealpha'] = 0.8

data = pd.read_csv('DMA4.csv')

from sklearn.model_selection import train_test_split
train_set, test_set = train_test_split(data, test_size=0.2, random_state=42)
original = train_set['Tg']
generated = test_set['Tg']

def get_stats(series):
    mean = np.mean(series)
    std = np.std(series, ddof=1)
    min_val = np.min(series)
    max_val = np.max(series)
    q75, q25 = np.percentile(series, [75, 25])
    iqr = q75 - q25
    n = len(series)
    return mean, std, min_val, max_val, iqr, n

orig_stats = get_stats(original)
gen_stats = get_stats(generated)

def plot_hist(ax, data, stats, color, title):
    mean, std, min_val, max_val, iqr, n = stats
    median = np.median(data)

    counts, bins, _ = ax.hist(
        data, bins=15, density=False, color=color,
        edgecolor='black', linewidth=0.8, alpha=0.8
    )
    bin_width = bins[1] - bins[0]

    x = np.linspace(min_val - std, max_val + std, 200)
    y = norm.pdf(x, mean, std) * n * bin_width
    norm_line, = ax.plot(x, y, color='black', linestyle='--', label='Normal line')

    mean_line = ax.axvline(mean, color='blue', linestyle='--', label='Mean line')
    median_line = ax.axvline(median, color='red', linestyle='--', label='Median line')

    ax.set_xlabel(r'$T_g$ (°C)', fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=8)

    stats_text = (
        f"SD: {std:.1f}\n"
        f"Min: {min_val:.0f}\n"
        f"Max: {max_val:.0f}\n"
        f"IQR: {iqr:.1f}\n"
        f"N: {n}"
    )

    leg1 = ax.legend(
        [norm_line, mean_line, median_line],
        [l.get_label() for l in [norm_line, mean_line, median_line]],
        fontsize=8.5,
        loc='upper left',
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        edgecolor='gray'
    )
    leg1.get_frame().set_linewidth(0.6)
    ax.add_artist(leg1)

    from matplotlib.lines import Line2D
    proxy = [Line2D([], [], color='none')]
    leg2 = ax.legend(
        proxy, [stats_text],
        fontsize=8.5,
        loc='upper left',
        bbox_to_anchor=(0.02, 0.7),
        frameon=True,
        edgecolor='gray',
        handlelength=0,
        handletextpad=0
    )
    leg2.get_frame().set_linewidth(0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.3)

    y_max = max(counts.max() * 1.1, y.max() * 1.1)
    ax.set_ylim(0, y_max)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

plot_hist(ax1, original, orig_stats, '#A6CEE3', 'Training Set')
plot_hist(ax2, generated, gen_stats, '#F4A7B9', 'Testing Set')

plt.tight_layout(pad=2.0, w_pad=3.0)
plt.show()
