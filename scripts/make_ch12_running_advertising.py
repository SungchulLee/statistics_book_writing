r"""12.6 모형 가정 점검의 줄기 자료 — Advertising 판매 자료의 그림을 만든다.

12.6 의 네 쪽(선형성 → 정규성 → 등분산성 → 독립성)은 같은 자료와 같은 모형
사다리를 줄기로 쓴다. 자료는 12.1 [다중선형회귀] 와 같은 URL 의 처음 140 행
(시장 140 곳)이고, 판매량(Sales)은 천 개, 광고비(TV·Radio·Newspaper)는 천 달러다.

모형 사다리
  M0  Sales ~ TV + Radio + Newspaper
  M1  Sales ~ TV + Radio + TV:Radio
  M2  Sales ~ np.sqrt(TV) + Radio + np.sqrt(TV):Radio

**공통 부분(자료 읽기 · 사다리 적합 · 글꼴과 색 · 저장)이 위에 있고, 쪽마다
함수를 아래에 하나씩 더한다.** 다른 쪽의 함수는 건드리지 않는다. 새 쪽 함수는
맨 아래 PAGES 에 등록한다.

만드는 파일 (모두 docs/ch12/assumptions/img/):
  선형성 (checking_linearity.md)
    running_scatter.png          판매량 대 세 광고비의 산점도
    running_m0_resid_fitted.png  M0 의 잔차–적합값 그림
    running_m0_ccpr.png          M0 의 성분+잔차 그림 셋
    running_tv_bend.png          M1 과 M2 의 잔차를 TV 에 대해
    running_ladder_resid.png     사다리 세 모형의 잔차–적합값 그림
  정규성 (checking_normality.md)
    running_qq_ladder.png        사다리 세 모형의 Q-Q 그림, TV<30 시장을 칠한다
    running_m2_tail.png          M2 의 히스토그램 · 모의 띠를 얹은 Q-Q · 시험 시장까지 TV 에 대해
  등분산성 (checking_homoscedasticity.md)
    running_m2_spread.png        M2 의 잔차–적합값 그림과 척도–위치 그림
    running_m2_spread_by_var.png M2 의 √|r| 를 TV 와 Radio 에 대해
    running_m2_wls.png           추정한 분산 함수와 OLS·WLS 계수의 자리
  독립성 (checking_independence.md)
    running_independence_order.png  M2 의 잔차를 파일 순서·적합값 순서로, 섞은 순서의 DW 분포

실행:  python3 scripts/make_ch12_running_advertising.py            (모든 쪽)
       python3 scripts/make_ch12_running_advertising.py linearity  (한 쪽만)
       저장소 최상위에서 돌린다.
필요:  numpy, pandas, statsmodels, matplotlib — 문서 빌드에는 필요하지 않다.
       PNG 는 커밋되므로 CI 에서 다시 그리지 않는다.
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- 공통 부분

plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

INK = "#37474F"
MUTED = "#90A4AE"
BLUE = "#1565C0"
ORANGE = "#E65100"
GREEN = "#2E7D32"
RED = "#C62828"
PURPLE = "#6A1B9A"

URL = ("https://raw.githubusercontent.com/justmarkham/scikit-learn-videos/"
       "8545c74961398def7724501648fd504dbf061b41/data/Advertising.csv")

FORMULAS = {
    "M0": "Sales ~ TV + Radio + Newspaper",
    "M1": "Sales ~ TV + Radio + TV:Radio",
    "M2": "Sales ~ np.sqrt(TV) + Radio + np.sqrt(TV):Radio",
}
LADDER_COLOR = {"M0": MUTED, "M1": ORANGE, "M2": BLUE}

OUT = "docs/ch12/assumptions/img/"


def load_data():
    """12.1 과 같은 자료의 처음 140 행(시장 140 곳)."""
    return pd.read_csv(URL, usecols=[1, 2, 3, 4]).iloc[:140]


def fit_ladder(d):
    """사다리의 세 모형을 적합해 {'M0': fit, 'M1': fit, 'M2': fit} 로 돌려준다."""
    return {k: smf.ols(f, d).fit() for k, f in FORMULAS.items()}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = OUT + name
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def clean(ax):
    ax.tick_params(labelsize=9, colors=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)


def smooth(x, y, frac=2 / 3):
    """LOWESS 평활선 (x 순서로 정렬된 두 열)."""
    s = lowess(np.asarray(y), np.asarray(x), frac=frac)
    return s[:, 0], s[:, 1]


# ---------------------------------------------------------------- 선형성

def linearity_scatter(d, fits):
    """판매량 대 세 광고비. 평활선을 얹는다."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, var, name in zip(axes, ["TV", "Radio", "Newspaper"],
                             ["TV 광고비", "라디오 광고비", "신문 광고비"]):
        ax.scatter(d[var], d.Sales, s=12, color=BLUE, alpha=0.55, lw=0)
        xs, ys = smooth(d[var], d.Sales)
        ax.plot(xs, ys, color=ORANGE, lw=2.2)
        r = np.corrcoef(d[var], d.Sales)[0, 1]
        ax.set_title(f"{name}   (상관 {r:.3f})", fontsize=11, color=INK)
        ax.set_xlabel(f"{var} (천 달러)", fontsize=10, color=INK)
        clean(ax)
    axes[0].set_ylabel("Sales (천 개)", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "running_scatter.png")


def linearity_m0_resid_fitted(d, fits):
    """M0 의 잔차–적합값 그림. 점 색은 TV 광고비."""
    m = fits["M0"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sc = ax.scatter(m.fittedvalues, m.resid, c=d.TV, cmap="viridis", s=18, lw=0)
    xs, ys = smooth(m.fittedvalues, m.resid)
    ax.plot(xs, ys, color=ORANGE, lw=2.4, label="LOWESS 평활선")
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("TV 광고비 (천 달러)", fontsize=9, color=INK)
    cb.ax.tick_params(labelsize=8)
    ax.set_xlabel("적합값 (M0)", fontsize=10, color=INK)
    ax.set_ylabel("잔차", fontsize=10, color=INK)
    ax.set_title("M0: Sales ~ TV + Radio + Newspaper", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    clean(ax)
    fig.tight_layout()
    save(fig, "running_m0_resid_fitted.png")


def linearity_m0_ccpr(d, fits):
    """M0 의 성분+잔차 그림 셋. 직선의 기울기는 늘 그 계수다."""
    m = fits["M0"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, var in zip(axes, ["TV", "Radio", "Newspaper"]):
        b = m.params[var]
        part = b * d[var] + m.resid
        ax.scatter(d[var], part, s=12, color=BLUE, alpha=0.55, lw=0)
        xx = np.linspace(d[var].min(), d[var].max(), 50)
        ax.plot(xx, b * xx, color=INK, lw=1.2, ls="--",
                label=f"기울기 {b:+.4f} (계수)")
        xs, ys = smooth(d[var], part)
        ax.plot(xs, ys, color=ORANGE, lw=2.2, label="LOWESS 평활선")
        ax.set_xlabel(f"{var} (천 달러)", fontsize=10, color=INK)
        ax.set_title(f"{var} 의 성분+잔차", fontsize=11, color=INK)
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9,
                  edgecolor="white")
        clean(ax)
    axes[0].set_ylabel("잔차 + 계수 × 변수", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "running_m0_ccpr.png")


def linearity_tv_bend(d, fits):
    """M1 과 M2 의 잔차를 TV 에 대해. TV 가 작은 시장의 과대예측이 사라지는가."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bins = [0, 30, 100, 200, 300]
    for ax, k, title in zip(axes, ["M1", "M2"],
                            ["M1: TV + Radio + TV:Radio",
                             "M2: √TV + Radio + √TV:Radio"]):
        m = fits[k]
        ax.axvspan(0, 30, color=RED, alpha=0.07, lw=0)
        ax.scatter(d.TV, m.resid, s=14, color=LADDER_COLOR[k], alpha=0.65, lw=0)
        xs, ys = smooth(d.TV, m.resid, frac=0.4)
        ax.plot(xs, ys, color=INK, lw=2.0, label="LOWESS 평활선")
        g = m.resid.groupby(pd.cut(d.TV, bins), observed=False).mean()
        for (lo, hi), v in zip(zip(bins[:-1], bins[1:]), g.values):
            ax.hlines(v, lo, hi, color=RED, lw=2.6)
            ax.text((lo + hi) / 2, v + 0.12, f"{v:+.2f}", ha="center",
                    va="bottom", fontsize=8.5, color=RED,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.85))
        ax.axhline(0, color=INK, lw=0.8, ls="--")
        ax.set_xlabel("TV (천 달러)", fontsize=10, color=INK)
        ax.set_title(title, fontsize=11, color=INK)
        clean(ax)
    axes[0].set_ylabel("잔차", fontsize=10, color=INK)
    axes[0].plot([], [], color=RED, lw=2.6, label="구간별 잔차 평균")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "running_tv_bend.png")


def linearity_ladder(d, fits):
    """사다리 세 모형의 잔차–적합값 그림. 세로축을 같게 둔다."""
    from statsmodels.stats.diagnostic import linear_reset
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    titles = {"M0": "M0: TV + Radio + Newspaper",
              "M1": "M1: TV + Radio + TV:Radio",
              "M2": "M2: √TV + Radio + √TV:Radio"}
    for ax, k in zip(axes, ["M0", "M1", "M2"]):
        m = fits[k]
        ax.scatter(m.fittedvalues, m.resid, s=12, color=LADDER_COLOR[k],
                   alpha=0.7, lw=0)
        xs, ys = smooth(m.fittedvalues, m.resid)
        ax.plot(xs, ys, color=INK, lw=2.0)
        ax.axhline(0, color=INK, lw=0.8, ls="--")
        p = linear_reset(m, power=3, use_f=True).pvalue
        s = np.sqrt(m.scale)
        mant, ex = f"{p:.1e}".split("e")
        ax.text(0.03, 0.04,
                f"$s$ = {s:.2f}\nRESET $p$ = ${mant} \\times 10^{{{int(ex)}}}$",
                transform=ax.transAxes, fontsize=9, color=INK, va="bottom")
        ax.set_xlabel("적합값", fontsize=10, color=INK)
        ax.set_title(titles[k], fontsize=11, color=INK)
        clean(ax)
    axes[0].set_ylabel("잔차", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "running_ladder_resid.png")


# ---------------------------------------------------------------- 정규성

def _studentized(m):
    """내적 스튜던트화 잔차 (statsmodels 의 resid_studentized_internal)."""
    return pd.Series(m.get_influence().resid_studentized_internal,
                     index=m.resid.index)


def normality_qq_ladder(d, fits):
    """사다리 세 모형의 Q-Q 그림. 세로축은 스튜던트화 잔차, TV<30 시장을 붉게."""
    from scipy import stats
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True)
    titles = {"M0": "M0: TV + Radio + Newspaper",
              "M1": "M1: TV + Radio + TV:Radio",
              "M2": "M2: √TV + Radio + √TV:Radio"}
    small = (d.TV < 30).to_numpy()
    for ax, k in zip(axes, ["M0", "M1", "M2"]):
        m = fits[k]
        r = _studentized(m).to_numpy()
        order = np.argsort(r)
        n = len(r)
        q = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
        rs, sm = r[order], small[order]
        ax.plot([-3, 3], [-3, 3], color=INK, lw=0.9, ls="--")
        ax.scatter(q[~sm], rs[~sm], s=14, color=BLUE, alpha=0.6, lw=0,
                   label="TV ≥ 30 (120 곳)")
        ax.scatter(q[sm], rs[sm], s=22, color=RED, alpha=0.9, lw=0,
                   label="TV < 30 (20 곳)")
        e = m.resid
        ax.text(0.04, 0.96,
                f"왜도 {stats.skew(e):+.2f}\n첨도 {stats.kurtosis(e, fisher=False):.2f}",
                transform=ax.transAxes, fontsize=9.5, color=INK, va="top")
        i130 = list(d.index[order]).index(130)
        ax.annotate("시장 130", (q[i130], rs[i130]), xytext=(18, 4),
                    textcoords="offset points", fontsize=8.5, color=RED,
                    arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
        ax.set_title(titles[k], fontsize=11, color=INK)
        ax.set_xlabel("표준정규 분위수", fontsize=10, color=INK)
        clean(ax)
    axes[0].set_ylabel("스튜던트화 잔차", fontsize=10, color=INK)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "running_qq_ladder.png")


def normality_m2_tail(d, fits):
    """M2 의 남은 꼬리. 히스토그램, 모의 띠를 얹은 Q-Q, 시험 시장까지 넣은 잔차 대 TV."""
    from scipy import stats
    m = fits["M2"]
    e = m.resid
    s = np.sqrt(m.scale)
    r = _studentized(m)
    n = len(r)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.25]))

    # 왼쪽 — 히스토그램과 정규곡선
    ax = axes[0]
    ax.hist(e, bins=24, density=True, color=BLUE, alpha=0.55, edgecolor="white")
    xx = np.linspace(-2.2, 1.6, 200)
    ax.plot(xx, stats.norm.pdf(xx, 0, s), color=INK, lw=1.6, label=f"N(0, s²), s = {s:.3f}")
    ax.annotate("시장 130", (e[130], 0.05), xytext=(e[130] + 0.15, 0.45),
                fontsize=8.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_xlabel("M2 의 잔차 (천 개)", fontsize=10, color=INK)
    ax.set_ylabel("밀도", fontsize=10, color=INK)
    ax.set_title("히스토그램", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    clean(ax)

    # 가운데 — Q-Q 와 정규 오차에서 모의한 95% 띠
    ax = axes[1]
    X = m.model.exog
    H = X @ np.linalg.solve(X.T @ X, X.T)
    hd = np.diag(H)
    rng = np.random.default_rng(1)
    sims = np.empty((2000, n))
    for b in range(2000):
        eps = rng.standard_normal(n)
        res = eps - H @ eps
        sb = np.sqrt(res @ res / m.df_resid)
        sims[b] = np.sort(res / (sb * np.sqrt(1 - hd)))
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    q = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    rs = np.sort(r.to_numpy())
    ax.fill_between(q, lo, hi, color=MUTED, alpha=0.35, lw=0,
                    label="정규 오차의 95% 띠")
    ax.plot([-3, 3], [-3, 3], color=INK, lw=0.9, ls="--")
    ax.scatter(q[1:], rs[1:], s=13, color=BLUE, alpha=0.7, lw=0)
    ax.scatter(q[:1], rs[:1], s=24, color=RED, lw=0)
    ax.annotate(f"시장 130 ({rs[0]:.2f})\n띠의 아래 끝 {lo[0]:.2f}", (q[0], rs[0]),
                xytext=(30, 28), textcoords="offset points", fontsize=8.5,
                color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    ax.set_xlabel("표준정규 분위수", fontsize=10, color=INK)
    ax.set_ylabel("스튜던트화 잔차", fontsize=10, color=INK)
    ax.set_title("Q-Q 그림", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    clean(ax)

    # 오른쪽 — 잔차 대 TV, 적합에 쓰지 않은 60 시장까지
    ax = axes[2]
    test = pd.read_csv(URL, usecols=[1, 2, 3, 4]).iloc[140:]
    et = test.Sales - m.predict(test)
    ax.axhspan(-1.96 * s, 1.96 * s, color=MUTED, alpha=0.18, lw=0)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.scatter(d.TV, e, s=13, color=BLUE, alpha=0.65, lw=0, label="적합한 140 시장")
    ax.scatter(test.TV, et, s=18, facecolor="none", edgecolor=ORANGE, lw=1.0,
               label="시험 60 시장")
    ax.scatter([d.TV[130]], [e[130]], s=26, color=RED, lw=0, zorder=3)
    ax.scatter([test.TV[155]], [et[155]], s=30, facecolor="none",
               edgecolor=RED, lw=1.4, zorder=3)
    ax.annotate(f"시장 130 (TV {d.TV[130]})", (d.TV[130], e[130]),
                xytext=(40, 30), textcoords="offset points", fontsize=8.5,
                color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    ax.annotate(f"시장 155 (TV {test.TV[155]}, 시험)", (test.TV[155], et[155]),
                xytext=(40, 6), textcoords="offset points", fontsize=8.5,
                color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    ax.text(300, 1.96 * s + 0.05, "±1.96 s", fontsize=8.5, color=INK,
            ha="right", va="bottom")
    ax.set_xlabel("TV (천 달러)", fontsize=10, color=INK)
    ax.set_ylabel("잔차 (천 개)", fontsize=10, color=INK)
    ax.set_title("잔차 대 TV", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    clean(ax)

    fig.tight_layout()
    save(fig, "running_m2_tail.png")


# ---------------------------------------------------------------- 등분산성

def _rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def homoscedasticity_spread(d, fits):
    """M2 의 잔차–적합값 그림(적합값 사분위별 ±2×폭)과 척도–위치 그림."""
    m = fits["M2"]
    e, f = m.resid, m.fittedvalues
    r = _studentized(m)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))

    ax = axes[0]
    band = pd.qcut(f, 4, labels=False)
    for k in range(4):
        sel = band == k
        lo, hi = f[sel].min(), f[sel].max()
        w = _rms(e[sel])
        ax.fill_between([lo, hi], -2 * w, 2 * w, color=BLUE, alpha=0.10, lw=0)
        ax.hlines([-2 * w, 2 * w], lo, hi, color=BLUE, lw=1.4)
        ax.text((lo + hi) / 2, 2 * w + 0.08, f"폭 {w:.2f}", ha="center",
                va="bottom", fontsize=8.5, color=BLUE)
    ax.scatter(f, e, s=13, color=INK, alpha=0.6, lw=0)
    ax.scatter([f[130]], [e[130]], s=26, color=RED, lw=0, zorder=3)
    ax.annotate("시장 130", (f[130], e[130]), xytext=(18, 0),
                textcoords="offset points", fontsize=8.5, color=RED, va="center")
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("적합값 (M2)", fontsize=10, color=INK)
    ax.set_ylabel("잔차 (천 개)", fontsize=10, color=INK)
    ax.set_title("잔차–적합값: 칸마다 ±2×폭", fontsize=11, color=INK)
    clean(ax)

    ax = axes[1]
    y = np.sqrt(np.abs(r))
    ax.scatter(f, y, s=13, color=INK, alpha=0.6, lw=0)
    ax.scatter([f[130]], [y[130]], s=26, color=RED, lw=0, zorder=3)
    xs, ys = smooth(f, y)
    ax.plot(xs, ys, color=ORANGE, lw=2.2, label="평활선 (140 시장)")
    keep = d.index != 130
    xs, ys = smooth(f[keep], y[keep])
    ax.plot(xs, ys, color=ORANGE, lw=1.6, ls="--", label="평활선 (시장 130 을 뺀)")
    ax.axhline(0.822, color=MUTED, lw=1.2, ls=":", label="등분산일 때의 높이 0.822")
    ax.set_xlabel("적합값 (M2)", fontsize=10, color=INK)
    ax.set_ylabel("√|스튜던트화 잔차|", fontsize=10, color=INK)
    ax.set_title("척도–위치", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    clean(ax)
    fig.tight_layout()
    save(fig, "running_m2_spread.png")


def homoscedasticity_by_var(d, fits):
    """M2 의 √|r| 를 TV 와 Radio 에 대해. 평활선은 시장 130 을 넣고 뺀 둘."""
    m = fits["M2"]
    r = _studentized(m)
    y = np.sqrt(np.abs(r))
    keep = d.index != 130
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, var in zip(axes, ["TV", "Radio"]):
        ax.scatter(d[var], y, s=13, color=INK, alpha=0.6, lw=0)
        ax.scatter([d[var][130]], [y[130]], s=26, color=RED, lw=0, zorder=3)
        xs, ys = smooth(d[var], y)
        ax.plot(xs, ys, color=ORANGE, lw=2.2, label="평활선 (140 시장)")
        xs, ys = smooth(d[var][keep], y[keep])
        ax.plot(xs, ys, color=ORANGE, lw=1.6, ls="--",
                label="평활선 (시장 130 을 뺀)")
        ax.annotate("시장 130", (d[var][130], y[130]), xytext=(14, -4),
                    textcoords="offset points", fontsize=8.5, color=RED)
        ax.axhline(0.822, color=MUTED, lw=1.0, ls=":")
        ax.set_xlabel(f"{var} (천 달러)", fontsize=10, color=INK)
        ax.set_title(f"√|r| 대 {var}", fontsize=11, color=INK)
        clean(ax)
    axes[0].set_ylabel("√|스튜던트화 잔차|", fontsize=10, color=INK)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "running_m2_spread_by_var.png")


def homoscedasticity_wls(d, fits):
    """왼쪽: |e| 대 TV 와 WLS 가 쓰는 sd 함수. 오른쪽: OLS·WLS 계수의 자리."""
    m = fits["M2"]
    e = m.resid
    v = smf.ols("le2 ~ np.sqrt(TV)", d.assign(le2=np.log(e ** 2))).fit()
    w = 1 / np.exp(v.fittedvalues)
    mw = smf.wls(FORMULAS["M2"], d, weights=w).fit()
    mw_hc = smf.wls(FORMULAS["M2"], d, weights=w).fit(cov_type="HC3")
    m_hc = smf.ols(FORMULAS["M2"], d).fit(cov_type="HC3")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0),
                             gridspec_kw=dict(width_ratios=[1.15, 1]))

    ax = axes[0]
    ax.scatter(d.TV, np.abs(e), s=13, color=INK, alpha=0.55, lw=0, label="|잔차|")
    tv = np.linspace(0.7, 300, 300)
    sd = np.sqrt(mw.scale * np.exp(v.params.iloc[0] + v.params.iloc[1] * np.sqrt(tv)))
    ax.plot(tv, sd, color=ORANGE, lw=2.2, label="WLS 가 쓰는 오차 sd")
    ax.axhline(np.sqrt(m.scale), color=BLUE, lw=1.4, ls="--",
               label=f"OLS 의 s = {np.sqrt(m.scale):.3f}")
    g = pd.qcut(d.TV, 4, labels=False)
    for k in range(4):
        sel = g == k
        ax.plot([d.TV[sel].median()], [_rms(e[sel])], "s", color=ORANGE,
                ms=7, mec="white", zorder=3)
    ax.plot([], [], "s", color=ORANGE, ms=7, mec="white", label="TV 사분위별 폭")
    ax.set_xlabel("TV (천 달러)", fontsize=10, color=INK)
    ax.set_ylabel("천 개", fontsize=10, color=INK)
    ax.set_title("추정한 분산 함수", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    clean(ax)

    ax = axes[1]
    names = list(m.params.index)
    labels = ["절편", "√TV", "Radio", "√TV:Radio"]
    unit = m_hc.bse
    for i, nm in enumerate(names):
        yy = len(names) - 1 - i
        for est, se, col, dy, lab in [
                (m.params[nm], m_hc.bse[nm], BLUE, 0.12, "OLS ± 1.96 HC3 SE"),
                (mw.params[nm], mw_hc.bse[nm], ORANGE, -0.12, "WLS ± 1.96 HC3 SE")]:
            c = (est - m.params[nm]) / unit[nm]
            hw = 1.96 * se / unit[nm]
            ax.plot([c - hw, c + hw], [yy + dy] * 2, color=col, lw=2.4,
                    label=lab if i == 0 else None)
            ax.plot([c], [yy + dy], "o", color=col, ms=6)
    ax.axvline(0, color=INK, lw=0.8, ls="--")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel("OLS 추정값에서의 거리 (OLS HC3 표준오차 단위)", fontsize=10, color=INK)
    ax.set_title("계수가 어디로 옮겨 가는가", fontsize=11, color=INK)
    ax.set_ylim(-0.5, len(names) - 0.2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0.0, 1.0))
    clean(ax)
    fig.tight_layout()
    save(fig, "running_m2_wls.png")


# ---------------------------------------------------------------- 독립성

def independence_order(d, fits):
    """M2 잔차를 파일 순서와 적합값 순서로 늘어놓고, 섞은 순서의 DW 분포에 견준다.

    쪽의 보기 1 과 같은 절차(seed 42, 2 만 번 섞기)라 수가 출력과 맞는다.
    """
    from statsmodels.stats.stattools import durbin_watson
    m = fits["M2"]
    e = m.resid.to_numpy()
    n = len(e)
    f = m.fittedvalues.to_numpy()
    o = np.argsort(f, kind="stable")
    aux = smf.ols(FORMULAS["M2"] + " + I(f**2) + I(f**3)", d.assign(f=f)).fit()
    dw_file = durbin_watson(e)
    dw_fit = durbin_watson(e[o])
    dw_aux = durbin_watson(aux.resid.to_numpy()[o])
    shuffle = np.random.default_rng(42)
    dws = np.array([durbin_watson(e[shuffle.permutation(n)]) for _ in range(20_000)])
    lo, hi = np.quantile(dws, [0.025, 0.975])

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    ax = axes[0]
    # 가로축은 0 부터 센 색인이다 — 쪽이 「시장 130」이라 부르는 점이 130 에 찍힌다
    ax.plot(np.arange(n), e, color=MUTED, lw=0.7)
    ax.scatter(np.arange(n), e, s=11, color=BLUE, lw=0, zorder=3)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("시장의 색인 (파일 순서, 0 부터)", fontsize=10, color=INK)
    ax.set_ylabel("M2 의 잔차 (천 개)", fontsize=10, color=INK)
    ax.set_title(f"파일 순서   DW = {dw_file:.3f}", fontsize=11, color=INK)
    clean(ax)

    ax = axes[1]
    ax.plot(np.arange(1, n + 1), e[o], color=MUTED, lw=0.7)
    ax.scatter(np.arange(1, n + 1), e[o], s=11, color=ORANGE, lw=0, zorder=3)
    xs, ys = smooth(np.arange(1, n + 1), e[o], frac=0.3)
    ax.plot(xs, ys, color=INK, lw=2.0)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("적합값의 순위 (작은 쪽부터)", fontsize=10, color=INK)
    ax.set_title(f"적합값 순서   DW = {dw_fit:.3f}", fontsize=11, color=INK)
    ax.sharey(axes[0])
    clean(ax)

    ax = axes[2]
    cnt, _, _ = ax.hist(dws, bins=60, color=MUTED, alpha=0.8, edgecolor="white", lw=0.3)
    ax.set_ylim(0, cnt.max() * 1.5)          # 범례가 막대 위에 앉도록
    ax.axvspan(lo, hi, color=GREEN, alpha=0.08)
    for v, col, lab in [(dw_file, BLUE, "파일 순서"),
                        (dw_fit, ORANGE, "적합값 순서"),
                        (dw_aux, PURPLE, "적합값 순서, RESET 항을 넣은 뒤")]:
        ax.axvline(v, color=col, lw=2.0, label=f"{lab}  {v:.3f}")
    ax.set_xlabel("DW", fontsize=10, color=INK)
    ax.set_ylabel("섞은 횟수", fontsize=10, color=INK)
    ax.set_title(f"행을 2만 번 섞은 DW   (가운데 95%: {lo:.3f} – {hi:.3f})",
                 fontsize=11, color=INK)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1,
              fontsize=8.5, loc="upper right")
    clean(ax)
    fig.tight_layout()
    save(fig, "running_independence_order.png")


# ---------------------------------------------------------------- 등록

PAGES = {
    "linearity": [linearity_scatter, linearity_m0_resid_fitted,
                  linearity_m0_ccpr, linearity_tv_bend, linearity_ladder],
    "normality": [normality_qq_ladder, normality_m2_tail],
    "homoscedasticity": [homoscedasticity_spread, homoscedasticity_by_var,
                         homoscedasticity_wls],
    "independence": [independence_order],
}


def main(argv):
    d = load_data()
    fits = fit_ladder(d)
    names = argv or list(PAGES)
    for name in names:
        for fn in PAGES[name]:
            fn(d, fits)


if __name__ == "__main__":
    main(sys.argv[1:])
