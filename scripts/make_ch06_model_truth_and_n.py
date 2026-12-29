"""6.1절 「모형을 세우면 무엇을 버는가」 — 모형이 맞을 때와 조금 틀렸을 때의 오차.

점은 쪽의 모의실험과 같은 방식으로 잰 값, 선은 쪽의 정리 1·2 가 준 식이다.

만드는 파일: docs/ch06/mle/img/model_truth_and_n.png
실행: python3 scripts/make_ch06_model_truth_and_n.py   (저장소 최상위에서)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/mle/img/"
BLUE, RED = "#4C78A8", "#C44E52"
m, k = 4.5, np.arange(60)
q = stats.poisson.pmf(k, m)
d1 = np.r_[0, q[:-1]] - q
d2 = np.r_[0, 0, q[:-2]] - 2 * np.r_[0, q[:-1]] + q
rng = np.random.default_rng(0)
ns = np.array([20, 50, 100, 200, 500, 1000, 2000, 5000])
grid = np.geomspace(20, 5000, 200)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
for ax, r, title in ((axes[0], 1.0, "참분포가 정말 포아송일 때"),
                     (axes[1], 1.5, "참분포의 분산이 평균의 1.5배일 때")):
    p = q if r == 1 else stats.nbinom.pmf(k, m / (r - 1), 1 / r)
    A = 1 - (p**2).sum()
    D = ((q - p) ** 2).sum()
    C = r * m * ((d1**2).sum() + ((q - p) * d2).sum())
    fit, emp = [], []
    for n in ns:
        c = rng.multinomial(n, p, size=4000)
        fit.append(((stats.poisson.pmf(k, (c @ k / n)[:, None]) - p) ** 2).sum(1).mean() ** 0.5)
        emp.append(((c / n - p) ** 2).sum(1).mean() ** 0.5)
    ax.plot(grid, np.sqrt(D + C / grid), color=BLUE, lw=2)
    ax.plot(grid, np.sqrt(A / grid), color=RED, lw=2)
    ax.plot(ns, fit, "o", color=BLUE)
    ax.plot(ns, emp, "s", color=RED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([20, 50, 200, 1000, 5000], ["20", "50", "200", "1000", "5000"])
    ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2], ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.set_xlabel("표본크기 n")
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.25)
    if r > 1:
        ns_ = (A - C) / D
        ax.axvline(ns_, color="#777777", ls="--", lw=1.2)
        ax.text(ns_ * 1.1, 0.16, f"n = {ns_:.0f} 에서 뒤집힌다", fontsize=12, color="#444444")
    print(r, A, D, C, np.round(fit, 4), np.round(emp, 4))
axes[0].set_ylabel("참 확률에서 벗어난 정도")
axes[0].text(300, 0.062, "관측한 비율", color=RED, fontsize=13)
axes[0].text(60, 0.018, "포아송 모형", color=BLUE, fontsize=13, ha="right")
axes[1].text(1300, 0.074, "포아송 모형", color=BLUE, fontsize=13)
axes[1].text(650, 0.02, "관측한 비율", color=RED, fontsize=13, ha="right")
fig.tight_layout()
fig.savefig(OUT + "model_truth_and_n.png", dpi=150)
