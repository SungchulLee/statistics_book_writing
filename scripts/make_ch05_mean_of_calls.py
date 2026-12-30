"""5.3절 「평균의 표집분포: 서른 개면 충분한가」 — 통화 1통, 5통, 30통의 평균.

통화 시간이 평균 5분인 지수분포를 따르면 n통의 평균은 정확히 감마분포를 따른다(정리 4).
같은 중심과 폭을 가진 정규곡선과 겹친다. 모의실험은 쓰지 않는다.

만드는 파일: docs/ch05/applications/img/mean_of_calls.png
실행:  python3 scripts/make_ch05_mean_of_calls.py   (저장소 최상위에서)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
GRAY, RED, BLUE = "#546E7A", "#D32F2F", "#1565C0"

fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), constrained_layout=True)
for ax, n, right in zip(axes, (1, 5, 30), (20, 14, 9)):
    se = 5 / np.sqrt(n)
    x = np.linspace(max(0, 5 - 4 * se), right, 800)
    wide = np.linspace(5 - 3.2 * se if n > 1 else -8, right, 800)
    y = stats.gamma.pdf(x, a=n, scale=5 / n)
    ax.fill_between(x, y, color=BLUE, alpha=0.18)
    ax.plot(x, y, color=BLUE, lw=2.6)
    ax.plot(wide, stats.norm.pdf(wide, 5, se), color=RED, lw=1.8, ls="--")
    ax.axvline(5, color=GRAY, lw=1.1, ls=":")
    ax.set_ylim(0, y.max() * 1.18)
    ax.set_title(f"{n}통" + (" (통화 하나하나)" if n == 1 else "의 평균"), fontsize=14)
    ax.set_xlabel("분", fontsize=11.5)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0].text(6.2, 0.13, "정확한 분포", color=BLUE, fontsize=12.5)
axes[0].text(10.2, 0.062, "정규곡선", color=RED, fontsize=12.5)
fig.savefig("docs/ch05/applications/img/mean_of_calls.png", dpi=130)
