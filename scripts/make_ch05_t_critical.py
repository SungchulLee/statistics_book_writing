"""5.2절 「t 분포: 1.96이 2.78이 되는 까닭」 — 표본이 다섯 개일 때 N(0,1) 과 t₄ 의 꼬리.

왼쪽은 두 밀도의 전체 모습, 오른쪽은 1.96 바깥의 오른쪽 꼬리만 확대한 것이다.

만드는 파일: docs/ch05/distributions/img/t_critical_n5.png
실행:  python3 scripts/make_ch05_t_critical.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
GRAY, RED = "#546E7A", "#D32F2F"
OUT = "docs/ch05/distributions/img/"

D = 4
z, c = norm.ppf(0.975), t.ppf(0.975, D)

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)

x = np.linspace(-5, 5, 801)
a.plot(x, norm.pdf(x), color=GRAY, lw=2.4)
a.plot(x, t.pdf(x, D), color=RED, lw=2.4)
a.axvspan(z, 5, color="#FFF3E0", zorder=0)
a.text(0.95, 0.34, "N(0, 1): σ로 나눈 값", color=GRAY, fontsize=12.5)
a.text(-4.8, 0.17, "자유도 4인 t 분포:\nS로 나눈 값", color=RED, fontsize=12.5)
a.set_title("전체 모습", fontsize=14)
a.set_ylim(0, 0.42); a.set_xlim(-5, 5)

x = np.linspace(z, 5, 400)
b.plot(x, norm.pdf(x), color=GRAY, lw=2.4)
b.plot(x, t.pdf(x, D), color=RED, lw=2.4)
b.fill_between(x, t.pdf(x, D), color=RED, alpha=0.13)
b.fill_between(x, norm.pdf(x), color=GRAY, alpha=0.35)
b.axvline(c, color=RED, lw=1.6, ls="--")
b.text(c + 0.06, 0.066, f"{c:.2f}\n이 바깥이 2.5%", color=RED, fontsize=12.5, va="center")
b.text(3.35, 0.034, f"N(0, 1): 1.96 바깥이 {100 * norm.sf(z):.1f}%", color=GRAY, fontsize=12.5, va="center")
b.text(3.35, 0.041, f"t 분포: 1.96 바깥이 {100 * t.sf(z, D):.1f}%", color=RED, fontsize=12.5, va="center")
b.set_title("오른쪽 꼬리를 확대한 모습", fontsize=14)
b.set_xlim(z, 5); b.set_ylim(0, 0.08)
b.set_xticks([1.96, 2.5, 3, 3.5, 4, 4.5, 5])

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("밀도", fontsize=11.5)
fig.savefig(OUT + "t_critical_n5.png", dpi=130)
