"""5.2절 「카이제곱분포: 분산에는 왜 ±가 없는가」 — 병 열 개, s = 8 mL.

왼쪽은 자유도 9인 카이제곱 밀도와 양쪽 2.5% 점, 오른쪽은 거기서 나온 σ의 95% 구간이다.

만드는 파일: docs/ch05/distributions/img/chi2_asymmetry.png
실행:  python3 scripts/make_ch05_chi2_asymmetry.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
GRAY, RED, BLUE = "#546E7A", "#D32F2F", "#1565C0"
OUT = "docs/ch05/distributions/img/"

d, s = 9, 8.0
lo, hi = chi2.ppf([0.025, 0.975], d)
a_, b_ = s * np.sqrt(d / hi), s * np.sqrt(d / lo)

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.0), constrained_layout=True)

x = np.linspace(0, 28, 800)
a.plot(x, chi2.pdf(x, d), color=GRAY, lw=2.4)
for m in (x <= lo, x >= hi):
    a.fill_between(x[m], chi2.pdf(x[m], d), color=RED, alpha=0.45)
a.axvline(d, color=GRAY, lw=1.2, ls=":")
a.text(d + 0.3, 0.108, "평균 9", color=GRAY, fontsize=12)
for v, h, word in ((lo, 0.011, "아래로"), (hi, 0.011, "위로")):
    a.annotate("", xy=(v, h), xytext=(d, h), arrowprops=dict(arrowstyle="->", color=RED, lw=1.6))
    a.text((v + d) / 2, h + 0.003, f"{word} {abs(v - d):.1f}", ha="center", color=RED, fontsize=12.5)
    a.text(v, -0.0085, f"{v:.2f}", ha="center", color=RED, fontsize=12)
a.set_xticks([0, 28]); a.set_ylim(0, 0.115); a.set_xlim(0, 28)
a.set_title("자유도 9인 카이제곱분포의 가운데 95%", fontsize=14)
a.set_ylabel("밀도", fontsize=11.5)

b.plot([a_, b_], [0, 0], color=BLUE, lw=7, solid_capstyle="butt")
b.plot([s], [0], "o", ms=12, color="black", zorder=5)
b.text(s, 0.12, "s = 8", ha="center", fontsize=13)
for v in (a_, b_):
    b.text(v, -0.2, f"{v:.1f}", ha="center", color=BLUE, fontsize=13)
b.text((a_ + s) / 2, 0.3, f"아래로 {s - a_:.1f}", ha="center", color=BLUE, fontsize=12.5)
b.text((b_ + s) / 2, 0.3, f"위로 {b_ - s:.1f}", ha="center", color=BLUE, fontsize=12.5)
b.axvline(5, color=RED, lw=1.6, ls="--")
b.text(4.85, 0.62, "기계의\n원래 값 5", ha="right", color=RED, fontsize=12.5)
b.set_xlim(3, 16); b.set_ylim(-0.5, 1); b.set_yticks([])
b.set_xlabel("표준편차 σ (mL)", fontsize=11.5)
b.set_title("σ의 95% 구간", fontsize=14)

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
b.spines["left"].set_visible(False)
fig.savefig(OUT + "chi2_asymmetry.png", dpi=130)
