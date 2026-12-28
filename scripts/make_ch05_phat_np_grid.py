r"""n 과 np 만 바꾼 한 실험 — p̂ 의 정확한 분포와 정규근사, 포아송 근사.

열은 기대 성공 횟수 np(2, 10, 50), 행은 표본크기 n(100, 10000).
막대는 정확한 이항확률, 빨간 곡선은 같은 중심과 폭의 정규곡선, 주황 점은 포아송 확률.
난수를 쓰지 않으며, 칸에 적은 최대 오차는 쪽의 코드가 찍는 표와 같다.

만드는 파일: docs/ch05/applications/img/phat_np_grid.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch05/applications/img/"
BLUE, RED, ORANGE = "#4C78A8", "#C44E52", "#E08214"
ranges = {2: (-3, 9), 10: (-1, 22), 50: (24, 76)}

fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharey="col")
for i, n in enumerate((100, 10000)):
    for j, mean in enumerate((2, 10, 50)):
        ax = axes[i, j]
        p = mean / n
        sd = np.sqrt(n * p * (1 - p))
        k = np.arange(n + 1)
        exact = stats.binom.cdf(k, n, p)
        err_n = np.abs(exact - stats.norm.cdf((k - mean) / sd)).max()
        err_p = np.abs(exact - stats.poisson.cdf(k, mean)).max()
        print(n, mean, f"{err_n:.4f} {err_p:.4f}")

        lo, hi = ranges[mean]
        ks = np.arange(max(lo, 0), hi + 1)
        g = np.linspace(lo, hi, 500)
        ax.bar(ks, stats.binom.pmf(ks, n, p), width=0.9, color=BLUE, alpha=0.6,
               label="정확한 이항확률")
        ax.plot(g, stats.norm.pdf(g, mean, sd), color=RED, lw=2, label="정규곡선")
        ax.plot(ks, stats.poisson.pmf(ks, mean), "o", color=ORANGE, ms=4.5,
                label="포아송 확률")
        ax.set_xlim(lo - 0.6, hi + 0.6)
        ax.set_title(f"$n={n}$,  $p={p:g}$", fontsize=12.5)
        ax.text(0.98, 0.95, f"최대 오차\n정규 {err_n:.4f}\n포아송 {err_p:.4f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=10.5)
        if i == 1:
            ax.set_xlabel("성공 횟수 $n\\hat{p}$")
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.annotate(f"$np={mean}$", (0.5, 1.16), xycoords="axes fraction",
                        ha="center", fontsize=15, fontweight="bold")
for ax in axes[:, 0]:
    ax.axvspan(-3.6, -0.5, color="#999999", alpha=0.18, lw=0)
    ax.set_ylabel("확률")
axes[0, 0].text(-3.4, 0.17, "있을 수\n없는 값", fontsize=10, color="#555555")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=11.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT + "phat_np_grid.png", dpi=150)
