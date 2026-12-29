"""5.1절 「독립이 아니면: 2008년 금융위기」 — 대출 100건의 부도 건수와, 묶음을 키울 때 부도율의 폭.

독립: 부도확률이 언제나 5%.  같은 경기: 열 해 중 아홉 해 3%, 한 해 23% (평균은 똑같이 5%).
모의실험이 아니라 이항확률로 정확히 계산한다.

만드는 파일: docs/ch05/foundations/img/shared_economy.png
실행:  python3 scripts/make_ch05_shared_economy.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
GRAY, RED = "#546E7A", "#D32F2F"

N, P, GOOD, BAD, W = 100, 0.05, 0.03, 0.23, 0.1
d = np.arange(0, 41)
ind = binom.pmf(d, N, P)
mix = (1 - W) * binom.pmf(d, N, GOOD) + W * binom.pmf(d, N, BAD)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)
for ax, y, c, t in ((axes[0], ind, GRAY, "서로 독립"), (axes[1], mix, RED, "같은 경기를 겪는다")):
    ax.bar(d, y, color=c, alpha=0.75, width=0.85)
    ax.axvspan(20.5, 40.5, color="#FFF3E0", zorder=0)
    ax.axvline(20.5, color="black", lw=1.2, ls="--")
    ax.text(30.5, 0.215, "20건을 넘으면\n손실", ha="center", va="center", fontsize=12)
    ax.set_ylim(0, 0.24); ax.set_xlim(-0.7, 40.5)
    ax.set_title(t, fontsize=14, color=c)
    ax.set_xlabel("대출 100건 가운데 부도 건수", fontsize=11.5)
    ax.set_ylabel("확률", fontsize=11.5)
axes[1].annotate("나쁜 해", xy=(23, 0.012), xytext=(27.5, 0.07), fontsize=12, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED))
axes[1].annotate("보통 해", xy=(4.6, 0.16), xytext=(9, 0.185), fontsize=12, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED))

ax = axes[2]
n = np.logspace(1, 6, 200)
inner = (1 - W) * GOOD * (1 - GOOD) + W * BAD * (1 - BAD)
between = W * (1 - W) * (BAD - GOOD) ** 2
ax.plot(n, 100 * np.sqrt(P * (1 - P) / n), color=GRAY, lw=2.4)
ax.plot(n, 100 * np.sqrt(inner / n + between), color=RED, lw=2.4)
ax.set_xscale("log")
ax.set_xticks([10, 100, 1000, 10**4, 10**5, 10**6])
ax.set_xticklabels(["10", "100", "1천", "1만", "10만", "100만"])
ax.minorticks_off(); ax.set_ylim(0, 10)
ax.text(10**4.6, 6.5, "같은 경기를 겪는다", color=RED, fontsize=12.5, ha="center")
ax.text(10**4.2, 0.9, "서로 독립", color=GRAY, fontsize=12.5, ha="center")
ax.set_title("더 많이 묶으면", fontsize=14)
ax.set_xlabel("묶은 대출의 수", fontsize=11.5); ax.set_ylabel("부도율의 표준편차 (%p)", fontsize=11.5)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
path = "docs/ch05/foundations/img/shared_economy.png"
fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight"); print("saved", path)
