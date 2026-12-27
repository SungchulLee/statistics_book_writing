"""12장 본문 그림 세 장 (성능 척도 하나 · 스플라인 둘).

만드는 파일:
  ch12/performance/img/two_residuals_carry_it.png     둘이 절반을 들고 있다
  ch12/splines_gams/img/knots_beat_degree.png         차수 대신 매듭
  ch12/splines_gams/img/effect_spread_over_basis.png  효과가 열에 흩어진다

본문 그림이 들머리의 수를 이미 그리고 있는 쪽에서는 그 그림이 건드리지
않는 각만 골랐다. 까닭은 함수마다 적어 두었다.
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
from scipy import stats

PERF = "docs/ch12/performance/img/"
SPL = "docs/ch12/splines_gams/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ════════════════════════════════════════════════════════════════════
def fig_two_residuals():
    """11.7 성능 척도 — 큰 잔차 둘이 MSE 의 절반을 들고 있다.

    쪽의 metric_disagreement 는 네 자가 엇갈리는 표를 그리고,
    aggregate_vs_person 상자는 분포와 개인을 가른다. 여기서는 들머리의
    둘째 문단 --- **엇갈림이 큰 잔차 둘에서 온다** --- 만 본다.
    자료는 이 책이 만든 것이다.
    """
    rng = np.random.default_rng(1171)
    n_tr, n_te = 120, 120
    x1 = rng.normal(0, 1, n_tr)
    e1 = rng.normal(0, 0.64, n_tr)
    e1[[7, 53]] = [5.0, -4.8]                  # 큰 잔차 둘을 심는다
    y1 = 1 + 2 * x1 + e1
    x2 = rng.normal(0, 1, n_te)
    y2 = 1 + 2 * x2 + rng.normal(0, 0.8, n_te)

    r = stats.linregress(x1, y1)
    rtr = y1 - (r.intercept + r.slope * x1)
    rte = y2 - (r.intercept + r.slope * x2)

    def mse(v):
        return (v ** 2).mean()

    def mae(v):
        return np.abs(v).mean()

    order = np.argsort(np.abs(rtr))[::-1]
    share_mse = np.cumsum(rtr[order] ** 2) / (rtr ** 2).sum()
    share_mae = np.cumsum(np.abs(rtr[order])) / np.abs(rtr).sum()
    keep = np.setdiff1d(np.arange(n_tr), order[:2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    kk = np.arange(1, 21)
    ax1.plot(kk, 100 * share_mse[:20], "o-", ms=7, lw=2.6, color="tab:red",
             label="MSE 에서 차지하는 몫")
    ax1.plot(kk, 100 * share_mae[:20], "s-", ms=7, lw=2.6, color="tab:blue",
             label="MAE 에서 차지하는 몫")
    ax1.plot([2], [100 * share_mse[1]], "o", ms=14, mfc="none",
             mec="tab:red", mew=2.4)
    ax1.annotate(f"가장 큰 둘이 MSE 의 {100 * share_mse[1]:.1f}%\n"
                 f"— MAE 에서는 {100 * share_mae[1]:.1f}% 뿐이다",
                 xy=(2, 100 * share_mse[1]), xytext=(6.5, 86), ha="left",
                 va="top", fontsize=11, color="tab:red", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.8))
    ax1.set_xticks([1, 5, 10, 15, 20])
    ax1.set_ylim(0, 100)
    ax1.set_xlabel(f"큰 잔차부터 센 개수 (훈련 관측 {n_tr} 개 가운데)",
                   fontsize=11)
    ax1.set_ylabel("누적 몫 (%)", fontsize=11)
    ax1.set_title("제곱은 큰 것을 제 크기의 제곱만큼 센다", fontsize=12.5)
    ax1.legend(fontsize=10.5, loc="lower right", framealpha=0.95)
    ax1.grid(alpha=0.25)

    GROUPS = [("MSE", mse(rtr), mse(rte), mse(rtr[keep])),
              ("MAE", mae(rtr), mae(rte), mae(rtr[keep]))]
    xs = np.arange(2)
    w = 0.26
    ax2.bar(xs - w, [g[1] for g in GROUPS], width=w * 0.92, color="tab:red",
            alpha=0.88, label="훈련")
    ax2.bar(xs, [g[2] for g in GROUPS], width=w * 0.92, color="tab:blue",
            alpha=0.88, label="시험")
    ax2.bar(xs + w, [g[3] for g in GROUPS], width=w * 0.92,
            color="0.62", alpha=0.9, label="훈련 — 큰 둘을 빼고")
    for i, g in enumerate(GROUPS):
        for j, v in enumerate(g[1:]):
            ax2.text(i + (j - 1) * w, v + 0.03, f"{v:.3f}", ha="center",
                     va="bottom", fontsize=10.5, fontweight="bold",
                     color="0.15")
    ax2.set_xticks(xs, ["MSE", "MAE"], fontsize=13)
    ax2.set_ylim(0, 1.55)
    ax2.set_ylabel("값", fontsize=11)
    ax2.set_title("MSE 만 「시험이 더 좋다」고 말한다", fontsize=12.5)
    ax2.legend(fontsize=10, loc="upper left", framealpha=0.95)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("자가 엇갈린 자리를 들여다보면 큰 잔차 둘이 들어 있다",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, PERF + "two_residuals_carry_it.png")

    print(f"\n[성능 척도] 이 책이 만든 자료 (훈련 {n_tr} · 시험 {n_te})")
    print(f"  MSE 훈련 {mse(rtr):.6f} · 시험 {mse(rte):.6f}  "
          f"({'시험이 더 좋다' if mse(rte) < mse(rtr) else '훈련이 더 좋다'})")
    print(f"  MAE 훈련 {mae(rtr):.6f} · 시험 {mae(rte):.6f}  "
          f"({'시험이 더 좋다' if mae(rte) < mae(rtr) else '훈련이 더 좋다'})")
    print(f"  가장 큰 잔차 둘이 MSE 의 {100 * share_mse[1]:.2f}% · "
          f"MAE 의 {100 * share_mae[1]:.2f}%")
    print(f"  그 둘을 빼면 훈련 MSE {mse(rtr[keep]):.6f} → 역전이 사라진다: "
          f"{mse(rte) > mse(rtr[keep])}")


# ════════════════════════════════════════════════════════════════════
def fig_knots_beat_degree():
    """11.8 스플라인 들머리 — 차수를 올리는 대신 매듭을 쓴다.

    쪽의 smoothing_tradeoff 는 매끄러움의 트레이드오프를 그린다. 여기서는
    들머리의 첫 문단 --- **차수를 높이면 다른 곳에서 진동이 생기는데
    매듭으로 끊으면 그렇지 않다** --- 만 본다.
    """
    f = lambda v: 1 / (1 + 25 * v ** 2)          # 룽게 함수
    xs = np.linspace(-1, 1, 21)
    ys = f(xs)
    g = np.linspace(-1, 1, 801)

    def spline_fit(x, y, knots, gg):
        def basis(v):
            cols = [np.ones_like(v), v, v ** 2, v ** 3]
            cols += [np.clip(v - k, 0, None) ** 3 for k in knots]
            return np.column_stack(cols)
        b = np.linalg.lstsq(basis(x), y, rcond=None)[0]
        return basis(gg) @ b

    KNOTS = np.linspace(-0.8, 0.8, 9)
    poly15 = np.polyval(np.polyfit(xs, ys, 15), g)
    spl = spline_fit(xs, ys, KNOTS, g)

    degs = np.arange(3, 19)
    err_poly = [np.max(np.abs(np.polyval(np.polyfit(xs, ys, d), g) - f(g)))
                for d in degs]
    ks = np.arange(1, 17)
    err_spl = [np.max(np.abs(spline_fit(xs, ys, np.linspace(-0.85, 0.85, k),
                                        g) - f(g))) for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax1.plot(g, f(g), "-", lw=2.6, color="0.25", label="참 곡선")
    ax1.plot(g, poly15, "-", lw=2.4, color="tab:red",
             label="전 범위에 $15$ 차 다항식 하나")
    ax1.plot(g, spl, "-", lw=2.4, color="tab:blue",
             label=f"매듭 {len(KNOTS)} 개로 끊은 $3$ 차 스플라인")
    ax1.plot(xs, ys, "o", ms=7, color="0.35", zorder=5)
    for k in KNOTS:
        ax1.axvline(k, color="tab:blue", lw=0.8, alpha=0.3)
    ax1.set_ylim(-0.6, 1.6)
    ax1.set_xlabel("x", fontsize=11)
    ax1.set_ylabel("y", fontsize=11)
    ax1.set_title("점 스물한 개를 두 가지로 맞췄다", fontsize=12.5)
    ax1.legend(fontsize=10, loc="upper left", framealpha=0.95)
    ax1.grid(alpha=0.25)

    ax2.plot(degs, err_poly, "o-", ms=7, lw=2.6, color="tab:red",
             label="차수를 올린다 (전 범위 하나)")
    ax2.plot(ks + 3, err_spl, "s-", ms=7, lw=2.6, color="tab:blue",
             label="매듭을 늘린다 ($3$ 차 스플라인)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-3, 60)
    ax2.set_yticks([1e-3, 1e-2, 1e-1, 1, 10],
                   ["0.001", "0.01", "0.1", "1", "10"])
    ax2.set_yticks([], minor=True)
    ax2.set_xlabel("쓴 모수의 수", fontsize=11)
    ax2.set_ylabel("참 곡선과의 최대 오차 (로그 척도)", fontsize=11)
    ax2.set_title("모수를 같은 수만큼 써도 결과가 갈린다", fontsize=12.5)
    ax2.legend(fontsize=10.5, loc="upper left", framealpha=0.95)
    ax2.grid(alpha=0.25)

    fig.suptitle("한 구역을 맞추려고 차수를 올리면 다른 곳이 출렁인다",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, SPL + "knots_beat_degree.png")

    print(f"\n[스플라인] 룽게 함수 · 점 {len(xs)} 개")
    print(f"  15 차 다항식의 최대 오차 "
          f"{np.max(np.abs(poly15 - f(g))):.4f}")
    print(f"  매듭 {len(KNOTS)} 개 스플라인의 최대 오차 "
          f"{np.max(np.abs(spl - f(g))):.4f}")


# ════════════════════════════════════════════════════════════════════
def fig_effect_spread_over_basis():
    """11.8 GAM — 효과가 기저 여러 열에 흩어진다.

    쪽의 backfitting_rounds 상자는 셈법을, 본문 그림 둘은 부분함수를
    그린다. 여기서는 들머리의 셋째 문단 --- **표의 어느 행도 효과를
    혼자 담지 못한다** --- 만 본다. 기저 계수 하나하나의 p 값과, 그것을
    다시 모은 곡선의 오르내림, 그리고 기저 전체를 한꺼번에 검정한 p 값을
    나란히 놓는다.
    """
    rng = np.random.default_rng(1174)
    n, K = 300, 10
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    y = 2.0 * x1 + 1.05 * np.sin(2 * np.pi * x2) + rng.normal(0, 0.5, n)

    knots = np.linspace(0, 1, K - 2)[1:-1]

    def basis(v):
        cols = [v, v ** 2, v ** 3]
        cols += [np.clip(v - k, 0, None) ** 3 for k in knots]
        return np.column_stack(cols)

    B = basis(x2)
    B = B - B.mean(axis=0)
    A = np.column_stack([np.ones(n), x1, B])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    dof = n - A.shape[1]
    s2 = (res ** 2).sum() / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), dof)

    gg = np.linspace(0, 1, 400)
    Bg = basis(gg) - basis(x2).mean(axis=0)
    fhat = Bg @ beta[2:]
    rng_fhat = fhat.max() - fhat.min()

    A0 = np.column_stack([np.ones(n), x1])
    b0 = np.linalg.lstsq(A0, y, rcond=None)[0]
    rss0 = ((y - A0 @ b0) ** 2).sum()
    rss1 = (res ** 2).sum()
    q = A.shape[1] - A0.shape[1]
    F = ((rss0 - rss1) / q) / (rss1 / dof)
    p_joint = stats.f.sf(F, q, dof)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    idx = np.arange(2, len(beta))
    ax1.bar(np.arange(len(idx)), pval[idx], width=0.56, color="tab:orange",
            alpha=0.88)
    ax1.axhline(0.05, color="tab:red", ls="--", lw=1.8)
    ax1.text(len(idx) - 0.5, 0.07, "$0.05$", ha="right", va="bottom",
             fontsize=11, color="tab:red", fontweight="bold")
    ax1.set_xticks(np.arange(len(idx)),
                   [f"기저\n{i + 1}" for i in range(len(idx))], fontsize=9.5)
    ax1.set_ylim(0, 1.30)
    ax1.set_ylabel("그 행 하나의 $p$ 값", fontsize=11)
    ax1.set_title(f"계수표의 기저 {len(idx)} 행 — 혼자서는 아무것도 아니다",
                  fontsize=12.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.text(0.5, 0.94, f"{(pval[idx] > 0.05).sum()} 행이 $0.05$ 위다",
             transform=ax1.transAxes, ha="center", va="top", fontsize=11.5,
             fontweight="bold", color="0.15",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))

    ax2.plot(gg, 1.05 * np.sin(2 * np.pi * gg), "--", lw=2.4, color="0.35",
             label="참 곡선")
    ax2.plot(gg, fhat, "-", lw=3.0, color="tab:blue",
             label="기저 계수를 다시 모은 곡선")
    ax2.annotate("", xy=(gg[int(np.argmax(fhat))], fhat.max()),
                 xytext=(gg[int(np.argmax(fhat))], fhat.min()),
                 arrowprops=dict(arrowstyle="<->", color="tab:red", lw=2.0))
    ax2.text(gg[int(np.argmax(fhat))] + 0.03, 0,
             f"오르내림 폭\n{rng_fhat:.4f}", ha="left", va="center",
             fontsize=11.5, color="tab:red", fontweight="bold")
    ax2.set_xlabel("$x_2$", fontsize=11)
    ax2.set_ylabel("부분함수", fontsize=11)
    ax2.set_title("흩어진 것을 다시 모으면", fontsize=12.5)
    ax2.legend(fontsize=10.5, loc="lower right", framealpha=0.95)
    ax2.grid(alpha=0.25)
    ax2.text(0.03, 0.04, f"기저 {len(idx)} 열을 한꺼번에 검정하면\n"
             f"$F = {F:.1f}$, $p$ 값이 $10^{{{int(np.floor(np.log10(p_joint)))}}}$ "
             f"보다 작다", transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=11, fontweight="bold", color="0.15",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))

    fig.suptitle("매끄러운 항의 효과는 표가 아니라 그림에서 읽는다",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    save(fig, SPL + "effect_spread_over_basis.png")

    print(f"\n[GAM] n = {n} · 기저 {len(idx)} 개")
    print(f"  기저 행의 p 값 최솟값 {pval[idx].min():.4f} · "
          f"0.05 위인 행 {(pval[idx] > 0.05).sum()} 개")
    print(f"  되찾은 부분함수의 오르내림 폭 {rng_fhat:.4f}")
    print(f"  기저 전체를 한꺼번에 검정: F = {F:.2f}, p = {p_joint:.3e}")


fig_two_residuals()
fig_knots_beat_degree()
fig_effect_spread_over_basis()
