r"""6.4 최대가능도 절에 남아 있던 여섯 쪽의 그림을 생성한다.

  ch07/theory/img/score_variance_information.png 점수의 분산이 정보량이다

실행:  python3 scripts/make_ch06_mle_examples_figures.py   (저장소 최상위에서)
필요:  numpy, scipy, matplotlib — 문서 빌드에는 필요하지 않다.
       그림은 PNG로 커밋되므로 CI에서 다시 그리지 않는다.
"""

import numpy as np
from scipy import special, stats
from scipy.special import digamma, polygamma

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

OUT = "docs/ch06/mle/img/"
# 7장(추정의 이론)으로 간 그림은 저장 위치가 다르다
THEORY = "docs/ch07/theory/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def bare_axis(ax):
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def clean_axis(ax):
    ax.tick_params(labelsize=10, colors=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)


# ==================================================================
# 5. 점수의 분산이 정보량이다
# ==================================================================
def score_variance_information():
    rng = np.random.default_rng(42)
    N = 200_000
    sigma = 2.0
    mu = 5.0
    data = rng.normal(mu, sigma, N)
    score = (data - mu) / sigma ** 2          # 정규분포 평균의 점수함수

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) 점수의 분포
    ax = axes[0]
    ax.hist(score, bins=90, density=True, color=BLUE_F, edgecolor=BLUE,
            linewidth=0.5)
    ax.axvline(0, color=RED, linewidth=1.8, zorder=6)
    ax.text(0.02, 0.92, f"평균 ${score.mean():.4f}$  (이론값 $0$)\n"
                        f"분산 ${score.var():.4f}$  (이론값 ${1/sigma**2:.2f}$)",
            transform=ax.transAxes, fontsize=11.5, color=INK, ha="left",
            va="top", linespacing=1.5)
    ax.text(0.02, 0.62, "점수가 크게 흔들릴수록\n자료가 모수를 잘 짚어낸다",
            transform=ax.transAxes, fontsize=10.5, color=MUTED, ha="left",
            va="top", linespacing=1.5)
    ax.set_xlabel("점수 $s(X; \\mu) = (X - \\mu)/\\sigma^2$", fontsize=11.5,
                  color=INK)
    bare_axis(ax)
    ax.set_title(f"$N({mu:g}, {sigma**2:g})$ 에서 뽑은 점수 {N//10000}만 개",
                 fontsize=12.5, pad=10)

    # (b) 네 분포에서 해석값과 수치값
    ax = axes[1]
    rows = [("정규 $\\mu$", 1 / sigma ** 2,
             ((rng.normal(mu, sigma, N) - mu) / sigma ** 2).var()),
            ("베르누이 $p$", 1 / (0.3 * 0.7),
             ((rng.binomial(1, 0.3, N) - 0.3) / (0.3 * 0.7)).var()),
            ("포아송 $\\lambda$", 1 / 3.0,
             ((rng.poisson(3.0, N) - 3.0) / 3.0).var()),
            ("지수 $\\lambda$", 1 / 2.0 ** 2,
             (1 / 2.0 - rng.exponential(1 / 2.0, N)).var())]
    ys = np.arange(len(rows))[::-1]
    ax.barh(ys + 0.18, [r[1] for r in rows], height=0.34, color=ORANGE_F,
            edgecolor=ORANGE, linewidth=1.4, label="해석값")
    ax.barh(ys - 0.18, [r[2] for r in rows], height=0.34, color=BLUE_F,
            edgecolor=BLUE, linewidth=1.4, label="점수의 표본분산")
    for y, r in zip(ys, rows):
        ax.text(max(r[1], r[2]) + 0.12, y, f"${r[1]:.3f}$", fontsize=10.5,
                color=INK, ha="left", va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.set_xlim(0, 6.6)
    ax.set_xlabel("$I(\\theta)$", fontsize=11.5, color=INK)
    clean_axis(ax)
    ax.legend(fontsize=10.5, frameon=False, loc="lower right")
    ax.set_title("네 분포에서 둘이 일치한다", fontsize=12.5, pad=10)

    fig.suptitle("피셔 정보량은 점수함수의 분산이다", fontsize=13.5, y=1.02)
    fig.tight_layout()
    save(fig, THEORY + "score_variance_information.png")


if __name__ == "__main__":
    score_variance_information()
