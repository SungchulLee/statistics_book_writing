r"""7.2 최대가능도 세 쪽의 그림을 생성한다.

세 쪽 모두 그림이 없던 곳이다. 쪽마다 그 쪽의 핵심 주장 하나를 그렸다.

만드는 파일:
  ch07/theory/img/sufficiency_compression.png   충분통계량은 무엇을 버리고 무엇을 남기나

실행:  python3 scripts/make_ch07_mle_figures.py   (저장소 최상위에서)
필요:  numpy, scipy, matplotlib — 문서 빌드에는 필요하지 않다.
       PNG는 커밋되므로 CI에서 다시 그리지 않는다.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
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


# ==================================================================
# 3. 충분통계량 — 같은 (x̄, s²) 를 가지면 가능도가 완전히 같다
# ==================================================================
def sufficiency_compression():
    rng = np.random.default_rng(404)
    n = 12
    target_mean, target_sd = 5.0, 2.0

    def force(y):
        """모양은 y 그대로 두고 (x̄, s) 만 목표값에 맞춘다."""
        z = (y - y.mean()) / y.std(ddof=1)
        return target_mean + target_sd * z

    datasets = [
        ("A  정규분포에서", force(rng.normal(0, 1, n)), BLUE),
        ("B  균등분포에서", force(rng.uniform(-1, 1, n)), GREEN),
        ("C  두 덩어리로", force(np.r_[rng.normal(-1, 0.18, n // 2),
                                   rng.normal(1, 0.18, n // 2)]), ORANGE),
        ("D  이상치 하나", force(np.r_[rng.normal(0, 0.28, n - 1), [6.0]]),
         PURPLE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0),
                             gridspec_kw={"width_ratios": [1.1, 1]})

    # --- (a) 생김새가 전혀 다른 네 자료 ---
    ax = axes[0]
    for k, (name, d, c) in enumerate(datasets):
        y = 3 - k
        ax.plot(d, np.full(n, y), "o", color=c, markersize=8.5, alpha=0.85,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        ax.plot([d.mean()], [y + 0.30], "v", color=INK, markersize=8,
                zorder=6)
        ax.text(-1.2, y, name, fontsize=11.5, color=c, ha="left",
                va="center")
        print(f"  {name}: xbar={d.mean():.6f}  s={d.std(ddof=1):.6f}  "
              f"최솟값={d.min():.2f}  최댓값={d.max():.2f}")

    ax.plot([target_mean, target_mean], [-0.35, 3.62], color=MUTED,
            linewidth=1.1, linestyle=":", zorder=3)
    ax.text(target_mean, 3.70, r"$\bar x = 5.00$", fontsize=11.5, color=INK,
            ha="center", va="bottom")
    ax.text(-1.2, -0.55,
            f"네 자료 모두 $n = {n}$, $\\bar x = 5.00$, $s^2 = 4.00$ 으로 똑같다.\n"
            "다른 것은 관측값들이 그 안에서 어떻게 흩어져 있는지뿐이다.",
            fontsize=11, color=INK, ha="left", va="top", linespacing=1.6)

    ax.set_xlim(-1.3, 11.8)
    ax.set_ylim(-1.35, 4.05)
    ax.set_yticks([])
    ax.set_xlabel("관측값", fontsize=12, color=INK)
    ax.tick_params(axis="x", labelsize=10, colors=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_title("생김새가 전혀 다른 네 자료", fontsize=13, pad=10)

    # --- (b) 그런데 프로파일 로그가능도는 하나로 포개진다 ---
    ax = axes[1]
    mu = np.linspace(2.6, 7.4, 500)
    for k, (name, d, c) in enumerate(datasets):
        vhat = ((d[:, None] - mu[None, :]) ** 2).mean(axis=0)
        prof = -n / 2 * (np.log(2 * np.pi) + np.log(vhat) + 1)
        # 네 곡선이 완전히 겹치므로 파선의 위상만 어긋나게 준다.
        ax.plot(mu, prof, color=c, linewidth=3.0,
                linestyle=(k * 7, (7, 21)), solid_capstyle="butt", zorder=5,
                label=name.split()[0])

    top = -n / 2 * (np.log(2 * np.pi) + np.log(target_sd ** 2 * (n - 1) / n)
                    + 1)
    ax.plot([target_mean], [top], "o", color=RED, markersize=9, zorder=8)
    # 파선을 짧게 끊어 아래쪽 설명글과 부딪히지 않게 한다.
    ax.plot([target_mean, target_mean], [top - 3.2, top], color=RED,
            linewidth=1.2, linestyle="--", zorder=4)
    ax.text(target_mean, top + 0.35, r"$\hat\mu = \bar x = 5.00$",
            fontsize=11.5, color=RED, ha="center", va="bottom")

    ax.text(target_mean, top - 3.75,
            "네 곡선이 완전히 포개져 있다.\n"
            "가능도는 자료를 오직 $\\bar x$ 와\n"
            "$\\sum (x_i - \\bar x)^2$ 을 통해서만 본다.",
            fontsize=11, color=INK, ha="center", va="top", linespacing=1.65)

    ax.set_xlim(2.6, 7.4)
    ax.set_ylim(top - 7.5, top + 1.6)
    ax.set_xlabel(r"$\mu$", fontsize=13, color=INK)
    ax.set_ylabel("프로파일 로그가능도", fontsize=12, color=INK)
    ax.tick_params(labelsize=10, colors=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    # 파선의 위상을 어긋나게 준 탓에 기본 범례 표본에는 색이 안 보인다.
    # 실선 대역을 따로 만들어 넣는다.
    proxies = [Line2D([0], [0], color=c, linewidth=3.0)
               for _, _, c in datasets]
    ax.legend(proxies, [name.split()[0] for name, _, _ in datasets],
              fontsize=11, frameon=False, loc="upper right", ncol=4,
              handlelength=1.6, columnspacing=1.0)
    ax.set_title("네 자료의 로그가능도", fontsize=13, pad=10)

    fig.suptitle("버려도 되는 것과 버리면 안 되는 것", fontsize=14.5, y=1.02)
    fig.tight_layout()
    save(fig, THEORY + "sufficiency_compression.png")


if __name__ == "__main__":
    sufficiency_compression()
