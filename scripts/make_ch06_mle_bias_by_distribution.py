r"""최대가능도추정량이 평균적으로 참값을 맞히는가 — 분포 다섯을 한 그림에.

왼쪽은 표본평균을 뒤집으면 왜 위로 치우치는지. 평균 2 분의 둘레로 같은 거리만큼
떨어진 두 표본평균(1.2 와 2.8)을 뒤집으면 한쪽이 훨씬 멀리 간다.
오른쪽은 추정량의 기댓값을 참값으로 나눈 비. 난수 없이 식으로 계산한다(기하분포는
음이항분포로 급수를 더한다). 기하분포의 참값은 쪽의 실험과 같은 p = 0.6 이다.

만드는 파일: docs/ch06/mle/img/mle_bias_by_distribution.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/ch06/mle/img/"
BLUE, RED, GRAY, GREEN = "#4C78A8", "#C44E52", "#888888", "#54A24B"

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))

m = np.linspace(0.75, 3.6, 300)
a.plot(m, 1 / m, color=BLUE, lw=2.2)
lo, hi = 1.2, 2.8
a.plot([lo, hi], [1 / lo, 1 / hi], "--", color=RED, lw=1.4)
a.plot([lo, hi], [1 / lo, 1 / hi], "o", color=RED, ms=8)
a.plot(2, 0.5, "o", color=BLUE, ms=8)
mid = (1 / lo + 1 / hi) / 2
a.plot(2, mid, "s", color=RED, ms=8)
a.annotate(f"뒤집은 두 값의 평균 {mid:.3f}", (2, mid), (2.15, 0.78), color=RED,
           arrowprops=dict(arrowstyle="->", color=RED))
a.annotate("평균을 뒤집은 값 0.5", (2, 0.5), (0.8, 0.3), color=BLUE,
           arrowprops=dict(arrowstyle="->", color=BLUE))
a.set_xticks([1.2, 2.0, 2.8])
a.set_xlabel("표본평균 간격 (분)")
a.set_ylabel("뒤집은 값 (분당 손님 수)")
a.set_title("같은 거리만큼 빗나가도 뒤집으면 한쪽이 더 멀다")

ns = np.arange(2, 41)
p = 0.6


def geo_ratio(n):
    k = np.arange(0, 4000)
    return np.sum(n / (n + k) * stats.nbinom.pmf(k, n, p)) / p


geo = np.array([geo_ratio(n) for n in ns])
b.plot(ns, ns / (ns - 1), "o-", color=RED, ms=4, label="지수분포의 λ")
b.plot(ns, geo, "s-", color="#E08A2E", ms=4, label="기하분포의 p (참값 0.6)")
b.plot(ns, np.ones(len(ns)), "-", color=GRAY, lw=2.5,
       label="베르누이 p, 포아송 λ, 정규 μ")
b.plot(ns, (ns - 1) / ns, "^-", color=BLUE, ms=4, label="정규분포의 σ²")
b.set_xlabel("표본크기 n")
b.set_ylabel("추정량의 기댓값 / 참값")
b.set_ylim(0.45, 2.05)
b.set_title("치우침은 n 이 커지면 사라진다")
b.legend(frameon=False)

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "mle_bias_by_distribution.png", dpi=150)
print(mid, geo[ns == 5], geo[ns == 20])
