"""5.2절 「F 분포: 분산을 나누어 평균을 견준다」 — 보리 품종 셋, 밭 열다섯 곳.

왼쪽은 가상의 수확량과 품종 평균, 오른쪽은 F(2, 12) 밀도와 관측값 6.92 이다.

만드는 파일: docs/ch05/distributions/img/f_barley.png
실행:  python3 scripts/make_ch05_f_barley.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
GRAY, RED, BLUE = "#546E7A", "#D32F2F", "#1565C0"

g = np.array([[59, 64, 58, 60, 59], [63, 60, 66, 61, 65], [66, 62, 69, 65, 68]], float)
means = g.mean(axis=1)
between = 5 * means.var(ddof=1)
within = g.var(axis=1, ddof=1).mean()
F = between / within

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)
for i, row in enumerate(g):
    a.plot(i + np.linspace(-0.14, 0.14, 5), row, "o", ms=8, color=BLUE, alpha=0.7)
    a.plot([i - 0.28, i + 0.28], [means[i]] * 2, color=RED, lw=3)
    a.text(i + 0.32, means[i], f"{means[i]:.0f}", color=RED, fontsize=14, va="center")
a.set_xticks(range(3)); a.set_xticklabels(["품종 가", "품종 나", "품종 다"], fontsize=13)
a.set_xlim(-0.5, 2.6); a.set_ylabel("수확량(kg)", fontsize=11.5)
a.set_title("점은 밭, 붉은 선은 품종의 평균", fontsize=14)

x = np.linspace(0, 9, 900)
b.plot(x, f.pdf(x, 2, 12), color=GRAY, lw=2.4)
tail = x >= F
b.fill_between(x[tail], f.pdf(x[tail], 2, 12), color=RED, alpha=0.6)
cut = f.ppf(0.95, 2, 12)
b.axvline(cut, ymax=0.42, color=GRAY, lw=1.3, ls="--")
b.text(cut, 0.45, f"5% 임계값 {cut:.2f}", ha="center", color=GRAY, fontsize=12)
b.annotate(f"우리 값 {F:.2f}\n오른쪽 넓이 1%", xy=(F, 0.012), xytext=(F, 0.24), ha="center",
           color=RED, fontsize=13, arrowprops=dict(arrowstyle="->", color=RED, lw=1.6))
b.set_xlim(0, 9); b.set_ylim(0, 1.05)
b.set_xlabel("두 분산의 비", fontsize=11.5); b.set_ylabel("밀도", fontsize=11.5)
b.set_title("품종에 차이가 없을 때 비의 분포", fontsize=14)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("docs/ch05/distributions/img/f_barley.png", dpi=130)
