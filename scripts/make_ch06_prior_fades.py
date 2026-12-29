"""6.2절 「베이즈 추정」 — 사전분포만 다르게 두고 동전을 더 던진다.

표본비율을 0.7 로 묶어 두고 n = 10, 100, 1000 에서 세 사람의 사후밀도를 겹쳐 그린다.
세 사전분포는 Beta(1,1), Beta(50,50), Beta(2,8) 이고 식으로 그린 곡선이다.

만드는 파일: docs/ch06/bayesian/img/prior_fades.png
실행: python3 scripts/make_ch06_prior_fades.py   (저장소 최상위에서)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/bayesian/img/"
people = [("갑  Beta(1, 1)", 1, 1, "#4C78A8"), ("을  Beta(50, 50)", 50, 50, "#C44E52"),
          ("병  Beta(2, 8)", 2, 8, "#54A24B")]
t = np.linspace(0, 1, 4001)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True)
for ax, n in zip(axes, (10, 100, 1000)):
    k = 7 * n // 10
    for name, a, b, c in people:
        y = beta.pdf(t, a + k, b + n - k)
        ax.plot(t, y, color=c, lw=2.4, label=name)
        ax.fill_between(t, y, color=c, alpha=0.12)
    ax.axvline(0.7, color="#555555", lw=1.2, ls="--")
    ax.set_title(f"{n:,}번 던져 앞면 {k}번", fontsize=13)
    ax.set_xlim(0.1, 1)
    ax.set_ylim(0, None)
    ax.set_yticks([])
    ax.set_xlabel("앞면이 나올 확률 θ", fontsize=12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_ylim(0, 12)
axes[0].legend(frameon=False, fontsize=11.5, loc="upper left")
axes[0].text(0.71, 11.2, "표본비율 0.7", color="#555555", fontsize=11)
fig.tight_layout()
fig.savefig(OUT + "prior_fades.png", dpi=160, facecolor="white", bbox_inches="tight")
