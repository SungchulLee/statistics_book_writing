r"""6.4 최대가능도 절의 개념 그림을 생성한다.

그림이 없던 쪽 가운데 개념을 떠받치는 다섯 쪽을 골랐다. log_likelihood 쪽은
"시각화"라는 제목을 달고도 그림이 없어 두 장을 넣는다. 3·5장 그림과 같은
팔레트를 쓴다.

  ch07/theory/img/fisher_curvature_se.png         곡률에서 표준오차로
  ch07/theory/img/mle_asymptotics.png             n 이 커지며 정규로

실행:  python3 scripts/make_ch06_mle_figures.py   (저장소 최상위에서)
필요:  numpy, matplotlib — 문서 빌드에는 필요하지 않다.
       그림은 PNG로 커밋되므로 CI에서 다시 그리지 않는다.
"""

from math import comb

import numpy as np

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
MUTED = "#90A4AE"
RED = "#D32F2F"

OUT = "docs/ch06/mle/img/"
# 7장(추정의 이론)으로 간 그림은 저장 위치가 다르다
THEORY = "docs/ch07/theory/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def normal_pdf(x, mu, sd):
    return np.exp(-((x - mu) / sd) ** 2 / 2) / (sd * np.sqrt(2 * np.pi))


def bare_axis(ax):
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


# ==================================================================
# 3·4. 쪽의 보기와 같은 자료로 그린 로그가능도
# ==================================================================
def _page_coins():
    """보기 1·3 과 같은 자료. 같은 시드이므로 k = 67 이 그대로 나온다."""
    rng = np.random.default_rng(1)
    coins = rng.binomial(n=1, p=0.7, size=100)
    return coins.sum(), len(coins)


# ==================================================================
# 5. 곡률에서 표준오차로
# ==================================================================
def fisher_curvature_se():
    k, n = _page_coins()
    mle = k / n
    se = np.sqrt(mle * (1 - mle) / n)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))

    # (a) 로그가능도와 그 2차 근사
    ax = axes[0]
    ps = np.linspace(mle - 0.22, mle + 0.22, 600)
    ll = k * np.log(ps) + (n - k) * np.log(1 - ps)
    ll_max = k * np.log(mle) + (n - k) * np.log(1 - mle)
    curv = n / (mle * (1 - mle))                 # -ℓ''(p̂) = n I(p̂)
    quad = ll_max - curv * (ps - mle) ** 2 / 2

    ax.plot(ps, ll, color=BLUE, linewidth=2.4, zorder=5, label="로그가능도")
    ax.plot(ps, quad, color=GREEN, linewidth=2.0, linestyle="--", zorder=6,
            label="꼭대기에서의 2차 근사")
    ax.plot([mle], [ll_max], "o", color=RED, markersize=8, zorder=7)
    # 점 오른쪽에 붙인다. 위에 두면 제목과 부딪힌다.
    ax.text(mle + 0.012, ll_max, "$\\hat p$", fontsize=12.5, color=RED,
            ha="left", va="center")
    ax.text(mle - 0.215, ll_max - 15.2,
            f"$-\\ell''(\\hat p) = n\\,I(\\hat p) = {curv:.0f}$",
            fontsize=12, color=GREEN, ha="left", va="center")
    ax.set_xlabel("모수 $p$", fontsize=11.5, color=INK)
    ax.set_ylabel("로그가능도", fontsize=11.5, color=INK)
    ax.tick_params(labelsize=10, colors=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.legend(fontsize=10.5, frameon=False, loc="lower center")
    ax.set_title("꼭대기 부근은 포물선으로 보인다", fontsize=13, pad=10)

    # (b) 그 곡률이 정하는 표집분포
    ax = axes[1]
    x = np.linspace(mle - 4.2 * se, mle + 4.2 * se, 600)
    y = normal_pdf(x, mle, se)
    ax.plot(x, y, color=BLUE, linewidth=2.3, zorder=5)
    ax.fill_between(x, y, where=np.abs(x - mle) <= 1.96 * se, color=BLUE,
                    alpha=0.18, zorder=3)
    top = y.max()
    for s in (-1.96, 1.96):
        ax.plot([mle + s * se, mle + s * se], [0, normal_pdf(mle + s * se,
                                                             mle, se)],
                color=RED, linewidth=1.4, linestyle="--", zorder=6)
    ax.text(mle, top * 0.42, "$\\hat p \\pm 1.96\\,\\widehat{SE}$",
            fontsize=12, color=INK, ha="center", va="center")
    ax.text(mle, top * 1.06,
            f"$\\widehat{{SE}} = 1/\\sqrt{{n I(\\hat p)}} = {se:.3f}$",
            fontsize=12, color=BLUE, ha="center", va="bottom")
    ax.set_xlabel("$\\hat p$ 의 표집분포", fontsize=11.5, color=INK)
    ax.set_ylim(0, top * 1.3)
    bare_axis(ax)
    ax.set_title("곡률이 크면 분포가 좁다", fontsize=13, pad=10)

    fig.suptitle("곡률을 재면 표준오차가 나온다", fontsize=13.5, y=1.02)
    fig.tight_layout()
    save(fig, THEORY + "fisher_curvature_se.png")


# ==================================================================
# 6. n 이 커지면 MLE 는 정규로 간다
# ==================================================================
def mle_asymptotics():
    rng = np.random.default_rng(0)
    lam, B = 1.0, 200_000
    ns = [5, 20, 100]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=False)
    for ax, n in zip(axes, ns):
        # 지수분포의 MLE 는 1/X̄ 이다. 유한 n 에서는 위로 치우쳐 있다.
        xbar = rng.gamma(shape=n, scale=1 / (lam * n), size=B)
        lam_hat = 1 / xbar
        se = lam / np.sqrt(n)                 # 1/sqrt(n I), I(λ) = 1/λ²

        lo, hi = lam - 3.6 * se, lam + 3.6 * se
        ax.hist(lam_hat, bins=np.linspace(lo, hi, 70), density=True,
                color=BLUE_F, edgecolor=BLUE, linewidth=0.6)
        x = np.linspace(lo, hi, 400)
        ax.plot(x, normal_pdf(x, lam, se), color=INK, linewidth=2.0,
                zorder=5, label="극한 정규분포")
        ax.axvline(lam, color=RED, linewidth=1.5, zorder=6)
        ax.axvline(lam_hat.mean(), color=GREEN, linewidth=1.5,
                   linestyle="--", zorder=6)

        ax.set_xlim(lo, hi)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=10, colors=INK, length=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.set_title(f"$n = {n}$     평균 $= {lam_hat.mean():.3f}$",
                     fontsize=12.5, pad=8)

    axes[0].legend(fontsize=10, frameon=False, loc="upper right")
    # n 이 작을 때 1/X̄ 의 오른쪽 꼬리는 그림 밖까지 이어진다. 잘라 놓고
    # 말하지 않으면 분포를 실제보다 얌전해 보이게 만든다.
    axes[0].text(0.98, 0.42, "오른쪽 꼬리는\n그림 밖까지 이어진다",
                 transform=axes[0].transAxes, fontsize=10, color=MUTED,
                 ha="right", va="top", linespacing=1.45)
    axes[0].text(0.02, 0.86, "붉은 선이 참값,\n초록 파선이 $\\hat\\lambda$ 의 평균",
                 transform=axes[0].transAxes, fontsize=10.5, color=INK,
                 ha="left", va="top", linespacing=1.45)
    fig.suptitle("지수분포 $\\hat\\lambda = 1/\\bar X$ — 편향이 사라지고 "
                 "모양이 정규로 간다", fontsize=13.5, y=1.02)
    fig.tight_layout()
    save(fig, THEORY + "mle_asymptotics.png")


if __name__ == "__main__":
    fisher_curvature_se()
    mle_asymptotics()
