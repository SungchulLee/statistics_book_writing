r"""6.5 베이즈 절에서 그림이 없던 네 쪽의 그림을 생성한다.

같은 절의 bayesian_beta_conjugate 쪽에는 이미 그림이 있다. 그 그림은 n 을
고정하고 사전분포를 바꿔 가며 민감도를 보이므로, 여기서는 그것과 겹치지
않는 네 가지를 그린다.

  ch06/bayesian/img/map_vs_mle_penalty.png          MAP = MLE + 벌점

실행:  python3 scripts/make_ch06_bayes_figures.py   (저장소 최상위에서)
필요:  numpy, scipy, matplotlib — 문서 빌드에는 필요하지 않다.
       그림은 PNG로 커밋되므로 CI에서 다시 그리지 않는다.
"""

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# === 공통 설정 ===
plt.rcParams["font.family"] = "Apple SD Gothic Neo"   # 한글 폰트
plt.rcParams["axes.unicode_minus"] = False

INK = "#37474F"
BLUE, BLUE_F = "#1565C0", "#DCEBFB"
ORANGE, ORANGE_F = "#E65100", "#FFE0B2"
GREEN, GREEN_F = "#33691E", "#C5E1A5"
PURPLE = "#6A1B9A"
MUTED = "#90A4AE"
RED = "#D32F2F"

OUT = "docs/ch06/bayesian/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def bare_axis(ax):
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


# ==================================================================
# 3. MAP = MLE + 벌점
# ==================================================================
def map_vs_mle_penalty():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # (a) 로그가능도 + 로그사전분포 = 로그사후분포
    ax = axes[0]
    xbar, n, sigma, s0 = 2.0, 1, 1.0, 1.0
    th = np.linspace(-1.6, 3.6, 700)
    ll = -n * (th - xbar) ** 2 / (2 * sigma ** 2)
    lp = -th ** 2 / (2 * s0 ** 2)
    lpost = ll + lp
    map_hat = n * s0 ** 2 / (n * s0 ** 2 + sigma ** 2) * xbar

    ax.plot(th, ll, color=GREEN, linewidth=2.2, label="로그가능도")
    ax.plot(th, lp, color=ORANGE, linewidth=2.2, label="로그 사전분포")
    ax.plot(th, lpost, color=BLUE, linewidth=2.8, label="둘의 합 = 로그 사후분포")

    for v, color, name in [(xbar, GREEN, "MLE"), (0.0, ORANGE, "사전평균"),
                           (map_hat, BLUE, "MAP")]:
        ax.plot([v, v], [-7.4, np.interp(v, th, lpost if color == BLUE
                                         else (ll if color == GREEN else lp))],
                color=color, linewidth=1.4, linestyle="--", zorder=3)
        ax.text(v, -7.7, f"{name}\n${v:g}$", fontsize=10.5, color=color,
                ha="center", va="top", linespacing=1.4)

    ax.add_patch(FancyArrowPatch((xbar, -5.6), (map_hat, -5.6),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=RED, linewidth=1.5, zorder=6))
    # 글자를 MLE 선 오른쪽에 둔다. 화살표 위에 두면 세로 파선 둘이 글자를 가른다.
    ax.text(xbar + 0.08, -5.6, "사전분포가\n끌어당긴 만큼",
            fontsize=10.5, color=RED, ha="left", va="center", linespacing=1.35)

    ax.set_xlim(-1.6, 3.6)
    ax.set_ylim(-7.4, 3.0)   # 위에 범례 자리를 둔다 (곡선과 겹치지 않게)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(fontsize=10.5, frameon=False, loc="upper left")
    ax.set_title(f"$n = {n}$, $\\bar x = {xbar:g}$, 사전분포 $N(0, 1)$",
                 fontsize=13, pad=10)

    # (b) 로그 사전분포가 곧 벌점이다
    ax = axes[1]
    t = np.linspace(-3, 3, 700)
    ax.plot(t, t ** 2 / 2, color=BLUE, linewidth=2.4,
            label="정규 사전분포  $\\theta^2 / 2\\sigma_0^2$  →  능형(L2)")
    ax.plot(t, np.abs(t), color=ORANGE, linewidth=2.4,
            label="라플라스 사전분포  $|\\theta| / b$  →  라쏘(L1)")
    ax.plot([0], [0], "o", color=RED, markersize=8, zorder=6)
    ax.annotate("$0$ 에서 꺾인다 —\n계수를 정확히 $0$ 으로 만든다",
                xy=(0, 0), xytext=(1.95, 0.62), fontsize=10.5, color=ORANGE,
                ha="center", va="center", linespacing=1.45,
                arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=1.2))
    ax.text(0, 3.45, "벌점 $= -\\log \\pi(\\theta)$", fontsize=12,
            color=INK, ha="center", va="top")

    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("모수 $\\theta$", fontsize=11.5, color=INK)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(fontsize=10.5, frameon=False, loc="upper center")
    ax.set_title("사전분포를 고르는 일이 벌점을 고르는 일이다", fontsize=13,
                 pad=10)

    fig.suptitle("MAP 는 로그가능도에 로그 사전분포를 더해 최대화한다",
                 fontsize=13.5, y=1.02)
    fig.tight_layout()
    save(fig, OUT + "map_vs_mle_penalty.png")


if __name__ == "__main__":
    map_vs_mle_penalty()
