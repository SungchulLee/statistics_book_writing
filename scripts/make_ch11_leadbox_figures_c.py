"""12장 본문 그림 네 장 (가정 점검 하나 · 진단 셋).

만드는 파일:
  ch12/assumptions/img/eye_sees_funnels.png         없는 깔때기를 보는 눈
  ch12/diagnostics/img/precision_not_coefficient.png 무너진 것은 정밀도다
  ch12/diagnostics/img/pairwise_misses_it.png        쌍만 보면 못 본다
  ch12/diagnostics/img/ceiling_draws_a_line.png      천장이 그리는 직선

본문 그림이 이미 들머리의 수를 그리고 있는 쪽에서는 그 그림이 건드리지
않는 각만 골랐다. 까닭은 함수마다 적어 두었다.
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
from scipy import stats

DIAG = "docs/ch12/diagnostics/img/"
# eye_sees_funnels 만 「잔차 분석」 쪽에 들어가고, 그 쪽은 12.7 에서 12.6 으로
# 옮겼다. 경로를 따라가지 않으면 다시 그릴 때 옛 자리에 고아가 생긴다.
ASSUM = "docs/ch12/assumptions/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ════════════════════════════════════════════════════════════════════
def fig_eye_sees_funnels():
    """11.4 잔차 — 1.94 배는 등분산에서 흔히 나온다.

    쪽의 residuals_48·_99 는 잔차 그림 자체를, residual_vs_observed 상자는
    가로축을 바꾸면 무늬가 생기는 것을 다룬다. 여기서는 그 셋이 건드리지
    않는 것 --- **들쭉날쭉함의 귀무분포** --- 만 본다. 등분산으로 일부러
    만든 자료에서 사분위 표준편차의 최대/최소 비가 얼마나 흔히 1.94 를
    넘는지 세고, 칸을 키우면 그 비가 어떻게 가라앉는지 본다.
    """
    N_PAGE, RATIO_PAGE = 50, 1.94
    REPS = 20_000
    rng = np.random.default_rng(1140)

    def ratio_sample(n, gen):
        x = gen.normal(0, 1, n)
        y = 1 + 2 * x + gen.normal(0, 3, n)       # 등분산으로 만든다
        res = stats.linregress(x, y)
        e = y - (res.intercept + res.slope * x)
        fit = res.intercept + res.slope * x
        q = np.quantile(fit, [0.25, 0.5, 0.75])
        g = np.digitize(fit, q)
        sds = np.array([e[g == k].std(ddof=1) for k in range(4)])
        return sds.max() / sds.min()

    rat = np.array([ratio_sample(N_PAGE, rng) for _ in range(REPS)])
    share = (rat >= RATIO_PAGE).mean()

    NS = [50, 100, 200, 400, 800, 1600]
    p95 = [np.quantile(rat, 0.95)]          # n = 50 은 위 실험을 그대로 쓴다
    for n in NS[1:]:
        v = np.array([ratio_sample(n, rng) for _ in range(4000)])
        p95.append(np.quantile(v, 0.95))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax1.hist(rat, bins=np.linspace(1, 6, 90), color="0.62", alpha=0.85)
    ax1.axvline(RATIO_PAGE, color="tab:red", lw=2.6)
    ax1.text(RATIO_PAGE + 0.08, ax1.get_ylim()[1] * 0.92,
             f"이 쪽이 본 {RATIO_PAGE} 배", fontsize=11.5, color="tab:red",
             fontweight="bold", va="top")
    ax1.set_xlim(1, 6)
    ax1.set_xlabel("사분위 네 칸의 잔차 표준편차 — 최대 ÷ 최소", fontsize=11)
    ax1.set_ylabel("횟수", fontsize=11)
    ax1.set_title(f"등분산으로 만든 자료 $n = {N_PAGE}$ 를 {REPS:,} 번",
                  fontsize=12.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.text(0.97, 0.55, f"그만큼 벌어지는 일이 {100 * share:.1f}%\n"
             f"중앙값은 {np.median(rat):.2f} 배다",
             transform=ax1.transAxes, ha="right", va="top", fontsize=11.5,
             fontweight="bold", color="0.15",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))

    ax2.plot(NS, p95, "o-", ms=9, lw=2.6, color="tab:purple")
    ax2.axhline(RATIO_PAGE, color="tab:red", ls="--", lw=1.8)
    ax2.text(1580, RATIO_PAGE + 0.06, f"{RATIO_PAGE} 배", ha="right",
             va="bottom", fontsize=10.5, color="tab:red", fontweight="bold")
    for n, v in zip(NS, p95):
        ax2.text(n, v + 0.07, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=10.5, color="tab:purple", fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xticks(NS, [str(n) for n in NS])
    ax2.set_xticks([], minor=True)
    ax2.set_ylim(1, 3.4)
    ax2.set_xlabel("표본 크기 n (로그 척도)", fontsize=11)
    ax2.set_ylabel("그 비의 $95$ 번째 백분위", fontsize=11)
    ax2.set_title("칸이 커져야 비가 가라앉는다", fontsize=12.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("눈이 보는 깔때기가 자료에 있는지 칸이 작아서인지는 "
                 "세어 보면 안다", fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, ASSUM + "eye_sees_funnels.png")

    print(f"\n[잔차] 등분산 n = {N_PAGE} · {REPS:,} 번")
    print(f"  비의 중앙값 {np.median(rat):.3f} · {RATIO_PAGE} 배 이상이 "
          f"{100 * share:.2f}% · 95 번째 백분위 {np.quantile(rat, .95):.3f}")
    for n, v in zip(NS, p95):
        print(f"  n = {n:>5d}  95 번째 백분위 {v:.3f}")


# ════════════════════════════════════════════════════════════════════
def fig_precision_not_coefficient():
    """12.7 영향점 — 무너진 것은 계수가 아니라 정밀도다.

    쪽의 influence_54 는 자료와 적합을, masking·delete_then_test 상자는
    가림과 걷어낸 뒤의 p 값을 다룬다. 여기서는 들머리의 첫 문단 ---
    **계수는 거의 안 움직이는데 그 곁의 구간이 벌어진다** --- 와, 쿡
    거리가 넷을 정확히 집어내는 모습만 본다. 자료는 쪽의 코드와 같다
    (np.random.seed(0), make_regression(100, 1, noise=10), 95~98 번을
    +80 · -80 · +60 · -60 으로 흔든다).
    """
    from sklearn.datasets import make_regression

    np.random.seed(0)
    X, y0 = make_regression(n_samples=100, n_features=1, noise=10)
    x = X.ravel()
    n = len(x)
    y = y0.copy()
    PLANT = [95, 96, 97, 98]
    for i, d in zip(PLANT, [80, -80, 60, -60]):
        y[i] += d

    def fit(yy):
        r = stats.linregress(x, yy)
        res = yy - (r.intercept + r.slope * x)
        s = np.sqrt((res ** 2).sum() / (n - 2))
        sxx = ((x - x.mean()) ** 2).sum()
        return r.slope, s, r.rvalue ** 2, stats.t.ppf(0.975, n - 2) * s / np.sqrt(sxx)

    b0, s0, r0, h0 = fit(y0)
    b1, s1, r1, h1 = fit(y)

    # 쿡 거리 --- 다시 적합하지 않고 잰다
    r = stats.linregress(x, y)
    res = y - (r.intercept + r.slope * x)
    sxx = ((x - x.mean()) ** 2).sum()
    lev = 1 / n + (x - x.mean()) ** 2 / sxx
    s2 = (res ** 2).sum() / (n - 2)
    cook = res ** 2 * lev / (2 * s2 * (1 - lev) ** 2)
    thr = 4 / n
    order = np.argsort(cook)[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9),
                                   gridspec_kw={"width_ratios": [1, 1.15]})

    NAMES = ["기울기", "잔차의 표준편차", "$R^2$", "기울기 구간의 반폭"]
    before = [b0, s0, r0, h0]
    after = [b1, s1, r1, h1]
    rel = [a / b for a, b in zip(after, before)]
    xs = np.arange(4)
    cols = ["tab:blue", "tab:red", "tab:red", "tab:red"]
    ax1.bar(xs, [100 * (v - 1) for v in rel], width=0.5, color=cols,
            alpha=0.88)
    ax1.axhline(0, color="0.15", lw=1.8)
    for x_, v, b, a in zip(xs, rel, before, after):
        ax1.text(x_, 100 * (v - 1) + np.sign(v - 1) * 2.2,
                 f"{100 * (v - 1):+.1f}%", ha="center",
                 va="bottom" if v > 1 else "top", fontsize=12,
                 fontweight="bold", color="0.15")
        ax1.text(x_, -62, f"{b:.4f}\n↓\n{a:.4f}", ha="center", va="top",
                 fontsize=10, color="0.3")
    ax1.set_xticks(xs, NAMES, fontsize=10.5)
    ax1.set_ylim(-115, 75)
    ax1.set_yticks([-50, -25, 0, 25, 50])
    ax1.set_ylabel("이상치 넷을 심은 뒤의 변화 (%)", fontsize=11)
    ax1.set_title("계수는 거의 그대로인데 그 곁이 벌어진다", fontsize=12.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2.vlines(np.arange(n), 0, cook, color="0.72", lw=1.6)
    ax2.plot(np.arange(n), cook, "o", ms=4, color="0.6")
    ax2.vlines(PLANT, 0, cook[PLANT], color="tab:red", lw=2.6)
    ax2.plot(PLANT, cook[PLANT], "o", ms=9, color="tab:red", zorder=5)
    ax2.axhline(thr, color="0.2", ls="--", lw=1.8)
    ax2.text(1, thr * 1.12, f"흔히 쓰는 기준 $4/n = {thr:.2f}$", fontsize=10.5,
             color="0.2", fontweight="bold")
    fifth = cook[order[4]]
    ax2.annotate(f"다섯째로 큰 값 {fifth:.4f}\n— 기준 아래다",
                 xy=(order[4], fifth), xytext=(26, 0.17), fontsize=10.5,
                 color="0.25", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="0.4", lw=1.6))
    ax2.set_xlim(-2, n + 1)
    ax2.set_ylim(0, max(cook) * 1.18)
    ax2.set_xlabel("관측 번호", fontsize=11)
    ax2.set_ylabel("쿡 거리", fontsize=11)
    ax2.set_title("다시 적합하지 않고 넷을 정확히 집어낸다", fontsize=12.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("계수를 읽는 사람은 아무 이상을 못 느끼는데 구간이 "
                 "벌어져 있다", fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, DIAG + "precision_not_coefficient.png")

    print(f"\n[영향점] 심기 전 → 후")
    for nm, b, a in zip(["기울기", "sigma", "R^2", "구간 반폭"],
                        before, after):
        print(f"  {nm:<10s} {b:9.4f} → {a:9.4f}  ({a / b:.3f} 배)")
    print(f"  쿡 거리 기준 {thr:.2f} 위: {np.sort(np.where(cook > thr)[0])} "
          f"· 다섯째 {fifth:.4f}")


# ════════════════════════════════════════════════════════════════════
def fig_pairwise_misses_it():
    """12.7 다중공선성 — 상관행렬이 깨끗해도 설계행렬은 특이할 수 있다.

    쪽의 multicollinearity_22 는 주택 자료의 VIF 를, longley 상자는 옛
    계산기 시절을 다룬다. 여기서는 들머리의 둘째·셋째 문단 --- **독립인
    m 개에 그 합을 얹으면 쌍별 상관이 모두 1/sqrt(m) 로 작아지는데 VIF 는
    십만에 이른다** --- 만 본다.
    """
    M_PAGE, N = 50, 5000
    TAU = 0.01            # 합에 섞는 아주 작은 잡음 (없으면 VIF 가 무한이다)
    ms = np.arange(2, 101)
    rng = np.random.default_rng(1141)

    Z = rng.normal(0, 1, (N, M_PAGE))
    X = np.column_stack([Z, Z.sum(axis=1) + rng.normal(0, TAU, N)])
    C = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices(M_PAGE + 1, 1)
    pair = np.abs(C[iu])

    vifs = []
    for j in range(M_PAGE + 1):
        others = np.delete(np.arange(M_PAGE + 1), j)
        A = np.column_stack([np.ones(N), X[:, others]])
        beta = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        res = X[:, j] - A @ beta
        r2 = 1 - (res ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        vifs.append(1 / (1 - r2))
    vifs = np.array(vifs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax1.plot(ms, 1 / np.sqrt(ms), "-", lw=2.8, color="tab:blue",
             label="합과 각 변수의 상관  $1/\\sqrt{m}$")
    for lv, nm, col in ((0.8, "흔히 쓰는 기준 0.8", "tab:red"),
                        (0.9, "0.9", "tab:orange")):
        ax1.axhline(lv, color=col, ls="--", lw=1.8)
        ax1.text(99, lv + 0.015, nm, ha="right", va="bottom", fontsize=10.5,
                 color=col, fontweight="bold")
    ax1.plot([M_PAGE], [1 / np.sqrt(M_PAGE)], "o", ms=13, color="tab:blue",
             zorder=5)
    ax1.annotate(f"$m = {M_PAGE}$ 이면 {1 / np.sqrt(M_PAGE):.3f}\n"
                 f"— 어떤 기준도 넘지 않는다",
                 xy=(M_PAGE, 1 / np.sqrt(M_PAGE)), xytext=(56, 0.46),
                 fontsize=11.5, color="tab:blue", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.8))
    ax1.set_xlim(2, 100)
    ax1.set_ylim(0, 1.0)
    ax1.set_xlabel("독립인 설명변수의 수 m", fontsize=11)
    ax1.set_ylabel("쌍별 상관의 절댓값", fontsize=11)
    ax1.set_title("독립인 m 개에 그 합을 하나 얹으면", fontsize=12.5)
    # 오른쪽 위에는 0.9 꼬리표가 있으므로 범례는 빈 왼쪽 아래에 둔다
    ax1.legend(fontsize=10.5, loc="lower left", framealpha=0.95)
    ax1.grid(alpha=0.25)

    ax2.hist(vifs, bins=np.logspace(np.log10(vifs.min() * 0.8),
                                    np.log10(vifs.max() * 1.2), 28),
             color="tab:red", alpha=0.8)
    ax2.set_xscale("log")
    ax2.set_xticks([1e4, 1e5, 1e6], ["10,000", "100,000", "1,000,000"])
    ax2.set_xticks([], minor=True)
    ax2.axvline(10, color="0.2", ls="--", lw=1.8)
    ax2.set_xlabel("VIF (로그 척도)", fontsize=11)
    ax2.set_ylabel("변수 수", fontsize=11)
    ax2.set_title(f"같은 자료의 VIF — 최댓값 {vifs.max():,.0f}",
                  fontsize=12.5)
    ax2.grid(axis="y", alpha=0.25)
    # 글상자가 막대를 가리지 않게 점선과 막대 사이에 둔다
    ax2.text(0.33, 0.95, f"중앙값 {np.median(vifs):,.0f}\n"
             f"쌍별 상관의 최댓값은 {pair.max():.3f} 뿐인데\n"
             f"VIF 는 모두 만을 넘는다",
             transform=ax2.transAxes, ha="center", va="top", fontsize=11.5,
             fontweight="bold", color="0.15",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))

    fig.suptitle("상관행렬이 깨끗하다고 공선성이 없는 것이 아니다",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, DIAG + "pairwise_misses_it.png")

    print(f"\n[공선성] m = {M_PAGE}, n = {N}, 합에 섞은 잡음 {TAU}")
    print(f"  쌍별 상관 최댓값 {pair.max():.4f} (이론값 "
          f"{1 / np.sqrt(M_PAGE):.4f})")
    print(f"  VIF 최댓값 {vifs.max():,.1f} · 중앙값 {np.median(vifs):,.1f}")


# ════════════════════════════════════════════════════════════════════
def fig_ceiling_draws_a_line():
    """12.7 다중회귀 진단 — 천장이 그리는 직선은 항등식이다.

    쪽의 multi_reg_diag_93 은 잔차-적합값 그림을, six_households 상자는
    같은 자료의 다른 이상한 칸을 다룬다. 여기서는 그 둘이 수로 말하지
    않는 것 --- **그 줄이 근사가 아니라 항등식이라는 것**과, 모형을
    고쳐도 줄이 사라지지 않는다는 것 --- 만 본다.

    자료는 쪽과 같은 California Housing 이다.
    """
    from sklearn.datasets import fetch_california_housing

    d = fetch_california_housing(download_if_missing=False)
    X, y = d.data, d.target
    cap = y.max()
    at_cap = y >= cap - 1e-9

    def fit_resid(Xm):
        A = np.column_stack([np.ones(len(Xm)), Xm])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        yhat = A @ beta
        return yhat, y - yhat

    yhat, res = fit_resid(X)
    sl = np.polyfit(yhat[at_cap], res[at_cap], 1)[0]

    # 모형을 키워도 줄은 그대로다 --- 로그 변환과 제곱항을 더해 본다
    Xb = np.column_stack([X, np.log1p(X[:, 0]), X[:, 0] ** 2,
                          X[:, 5] ** 2, X[:, 0] * X[:, 5]])
    yhat2, res2 = fit_resid(Xb)
    sl2 = np.polyfit(yhat2[at_cap], res2[at_cap], 1)[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), sharey=True)

    for ax, yh, rs, s, name in ((ax1, yhat, res, sl, "원래 설명변수 여덟"),
                                (ax2, yhat2, res2, sl2,
                                 "로그 · 제곱 · 교호작용을 더한 모형")):
        ax.scatter(yh[~at_cap], rs[~at_cap], s=4, color="0.72", alpha=0.35,
                   edgecolors="none")
        g = np.array([yh[at_cap].min(), yh[at_cap].max()])
        ax.plot(g, cap - g, "--", lw=3.2, color="0.15", zorder=4)
        ax.scatter(yh[at_cap], rs[at_cap], s=12, color="tab:red", alpha=0.9,
                   edgecolors="none", zorder=5)
        ax.axhline(0, color="0.3", lw=1.4)
        ax.set_xlim(-0.6, 6.2)
        ax.set_ylim(-4.2, 4.2)
        ax.set_xlabel("적합값", fontsize=11)
        ax.set_title(f"{name}\n천장 위 점에 맞춘 기울기 {s:.6f}",
                     fontsize=12)
        ax.grid(alpha=0.25)
    ax1.set_ylabel("잔차", fontsize=11)
    ax1.text(0.03, 0.04, f"반응변수가 {cap} 에서 중도절단되어 있다\n"
             f"그 점이 {at_cap.sum():,} 건 · 전체의 "
             f"{100 * at_cap.mean():.2f}%", transform=ax1.transAxes,
             ha="left", va="bottom", fontsize=11, fontweight="bold",
             color="0.15",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))
    ax2.text(0.97, 0.04, "항을 더해도 줄은 그대로다\n"
             "— 모형이 아니라 기록 방식에서 왔기 때문이다",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=11,
             fontweight="bold", color="tab:red",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.94, edgecolor="tab:red", lw=1.0))

    fig.suptitle(f"잔차 = {cap} 빼기 적합값 — 근사가 아니라 항등식이다",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, DIAG + "ceiling_draws_a_line.png")

    print(f"\n[진단] California Housing n = {len(y):,}")
    print(f"  천장값 {cap} · 그 위 {at_cap.sum():,} 건 "
          f"({100 * at_cap.mean():.2f}%)")
    print(f"  천장 점에 맞춘 기울기: 기본 모형 {sl:.6f} · "
          f"항을 더한 모형 {sl2:.6f}")


fig_eye_sees_funnels()
fig_precision_not_coefficient()
fig_pairwise_misses_it()
fig_ceiling_draws_a_line()
