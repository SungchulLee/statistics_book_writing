"""15장 들어가는 이야기 그림 — 넷째 그룹 셋.

  22. financial_volatility  꼬리에는 버티고 군집 앞에서는 함께 무너진다
  24. bootstrap_variance    부트스트랩도 분산 앞에서는 반쯤만 듣는다
  26. bayesian_variance     베이즈라고 분포 가정이 없는 것이 아니다

만드는 파일:
  docs/ch15/applications/img/robust_to_tails_not_to_clustering.png
  docs/ch15/advanced_methods/img/bootstrap_half_fixes_it.png
  docs/ch15/advanced_methods/img/bayes_inherits_the_assumption.png
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
from scipy import stats

APP = "docs/ch15/applications/img/"
ADV = "docs/ch15/advanced_methods/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ════════════════════════════════════════════════════════════════════
# 22. financial_volatility — 꼬리에 듣던 것이 종속에는 안 듣는다
#
# 쪽의 volatility_estimation_noise 가 「일정한데 흔들린다」를,
# volatility_clustering 이 군집 자체를 그린다. 들머리의 **셋째 문단**은
# 그 둘이 건드리지 않는다 — 「군집까지 넣으면 세 검정이 함께 무너진다.
# 꼬리에는 듣던 로버스트성이 종속에는 듣지 않는 것이다.」
#
# 세 검정 × 세 세계(독립 정규 · 독립 두꺼운 꼬리 · 군집)를 나란히 놓으면
# 가운데 칸에서 갈라지던 것이 오른쪽 칸에서 다시 모인다.
# ════════════════════════════════════════════════════════════════════
N22, REPS22 = 250, 4000
r22 = np.random.default_rng(15_322)


def garch(n, rng, omega=0.05, a=0.10, b=0.85, burn=300):
    m = n + burn
    e = np.empty(m)
    s2 = omega / (1 - a - b)
    for i in range(m):
        e[i] = rng.standard_normal() * np.sqrt(s2)
        s2 = omega + a * e[i] ** 2 + b * s2
    return e[burn:]


WORLDS = [("독립 정규", lambda n: r22.standard_normal(n)),
          ("독립 두꺼운 꼬리", lambda n: r22.standard_t(5, n)
           * np.sqrt(3 / 5)),
          ("뭉쳐 오는 변동성", lambda n: garch(n, r22))]
res22 = {nm: [] for nm in ("F 검정", "브라운–포사이드", "플리그너–킬린")}
for wnm, gen in WORLDS:
    cnt = {k: 0 for k in res22}
    for _ in range(REPS22):
        x = gen(2 * N22)
        a_, b_ = x[:N22], x[N22:]
        d = N22 - 1
        fr = a_.var(ddof=1) / b_.var(ddof=1)
        pf = 2 * min(stats.f.cdf(fr, d, d), stats.f.sf(fr, d, d))
        cnt["F 검정"] += pf < 0.05
        cnt["브라운–포사이드"] += stats.levene(a_, b_,
                                        center="median").pvalue < 0.05
        cnt["플리그너–킬린"] += stats.fligner(a_, b_).pvalue < 0.05
    for k in res22:
        res22[k].append(cnt[k] / REPS22)
print("\n[financial_volatility] 세 세계에서 세 검정 "
      f"(두 기간 각 {N22} 일, 변동성은 어느 쪽도 변하지 않는다)")
for k, v in res22.items():
    print(f"  {k:12s}: " + " · ".join(f"{x:.3f}" for x in v))

fig, ax = plt.subplots(figsize=(11.0, 5.8))
xx = np.arange(len(WORLDS))
w = 0.26
COL22 = [("F 검정", "tab:red"), ("브라운–포사이드", "tab:blue"),
         ("플리그너–킬린", "tab:green")]
for i, (nm, c) in enumerate(COL22):
    ax.bar(xx + (i - 1) * w, res22[nm], width=w, color=c, label=nm)
    for j in xx:
        ax.text(xx[j] + (i - 1) * w, res22[nm][j] + 0.008,
                f"{res22[nm][j]:.3f}", ha="center", va="bottom",
                fontsize=10.3, fontweight="bold", color=c)
ax.axhline(0.05, color="0.2", lw=2.2, ls="--")
ax.set_xticks(xx, [nm for nm, _ in WORLDS], fontsize=12.5)
ax.set_xlabel("자료가 오는 방식 (어느 쪽도 변동성이 변하지 않았다)",
              fontsize=12)
ax.set_ylabel("「변동성이 달라졌다」고 답하는 비율", fontsize=12)
ax.set_ylim(0, max(max(v) for v in res22.values()) * 1.32)
ax.legend(fontsize=11.5, loc="upper left")
ax.grid(axis="y", alpha=0.25)
# 화살촉을 막대 위 수보다 높이 둔다 — 막대 끝을 가리키면 수(0.051)를 덮는다
ax.annotate("꼬리에는 두 쪽이 버티는데", xy=(1 + 0.0, res22["브라운–포사이드"][1] + 0.035),
            xytext=(0.62, 0.30), fontsize=11.8, color="tab:blue",
            fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.9))
# 글자는 두 묶음 사이 빈자리에 두고 오른쪽으로 가리킨다 — 막대 위에 얹으면 가린다
ax.annotate("군집 앞에서는 셋이 함께 무너진다", xy=(1.62, 0.40),
            xytext=(1.56, 0.45), fontsize=11.8, color="0.2",
            fontweight="bold", ha="right", va="bottom",
            arrowprops=dict(arrowstyle="->", color="0.2", lw=1.9))
ax.set_title("로버스트성은 꼬리에 대한 것이지 종속에 대한 것이 아니다",
             fontsize=13)
fig.suptitle("변동성이 그대로인데 달라졌다고 답한다", fontsize=15, y=0.975)
plt.tight_layout()
save(fig, APP + "robust_to_tails_not_to_clustering.png")


# ════════════════════════════════════════════════════════════════════
# 24. bootstrap_variance — 부트스트랩도 반쯤만 듣는다
#
# 쪽의 bootstrap_vs_f_size 는 **두** 검정(부트스트랩과 F)의 크기를 그린다.
# 들머리의 셋째 문단은 거기에 **셋째**를 들여온다 — 「그 0.089 도 명목값의
# 두 배이고, 같은 조건에서 브라운–포사이드는 0.048 이다. 부트스트랩도
# 분산 앞에서는 반쯤만 듣는다.」 셋을 나란히 놓아야 「반쯤」이 보인다.
# ════════════════════════════════════════════════════════════════════
N24, REPS24, B24 = 20, 1500, 399
r24 = np.random.default_rng(15_324)
POP24 = [("정규", lambda n: r24.standard_normal(n)),
         ("t(5)", lambda n: r24.standard_t(5, n)),
         ("지수", lambda n: r24.exponential(1.0, n)),
         ("로그정규", lambda n: np.exp(r24.normal(0, 1, n)))]
res24 = {nm: [] for nm in ("F 검정", "부트스트랩", "브라운–포사이드")}
for pnm, gen in POP24:
    cnt = {k: 0 for k in res24}
    for _ in range(REPS24):
        a_, b_ = gen(N24), gen(N24)
        d = N24 - 1
        fr = a_.var(ddof=1) / b_.var(ddof=1)
        pf = 2 * min(stats.f.cdf(fr, d, d), stats.f.sf(fr, d, d))
        cnt["F 검정"] += pf < 0.05
        cnt["브라운–포사이드"] += stats.levene(a_, b_,
                                        center="median").pvalue < 0.05
        # 귀무를 올바르게 부과한다 — 각자의 표준편차로 나눠 척도를 맞춘다
        za = (a_ - a_.mean()) / a_.std(ddof=1)
        zb = (b_ - b_.mean()) / b_.std(ddof=1)
        pool = np.r_[za, zb]
        obs = abs(np.log(fr))
        ia = r24.integers(0, len(pool), (B24, N24))
        ib = r24.integers(0, len(pool), (B24, N24))
        boot = np.abs(np.log(pool[ia].var(1, ddof=1)
                             / pool[ib].var(1, ddof=1)))
        cnt["부트스트랩"] += (boot >= obs).mean() < 0.05
    for k in res24:
        res24[k].append(cnt[k] / REPS24)
print(f"\n[bootstrap_variance] 집단당 {N24}, 등분산이 참")
for k, v in res24.items():
    print(f"  {k:12s}: " + " · ".join(f"{x:.3f}" for x in v))

fig, ax = plt.subplots(figsize=(11.0, 5.8))
xx = np.arange(len(POP24))
w = 0.26
for i, (nm, c) in enumerate([("F 검정", "tab:red"),
                             ("부트스트랩", "tab:orange"),
                             ("브라운–포사이드", "tab:blue")]):
    ax.bar(xx + (i - 1) * w, res24[nm], width=w, color=c, label=nm)
    for j in xx:
        ax.text(xx[j] + (i - 1) * w, res24[nm][j] + 0.008,
                f"{res24[nm][j]:.3f}", ha="center", va="bottom",
                fontsize=10.3, fontweight="bold", color=c)
ax.axhline(0.05, color="0.2", lw=2.2, ls="--")
ax.axhline(0.10, color="0.5", lw=1.8, ls=":")
ax.set_xticks(xx, [nm for nm, _ in POP24], fontsize=12.5)
ax.set_xlabel("모집단 (분산은 어느 자리에서나 두 집단이 같다)",
              fontsize=12)
ax.set_ylabel("「분산이 다르다」고 답하는 비율", fontsize=12)
ax.set_ylim(0, max(max(v) for v in res24.values()) * 1.3)
ax.legend(fontsize=11.5, loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.text(xx[0] - 0.42, 0.112, "두 배 선 (0.10)", ha="left", va="bottom",
        fontsize=10.8, color="0.45", fontweight="bold")
ax.annotate("재표집이 F 의 왜곡을 크게 덜어 주지만\n"
            "명목선까지는 못 데려간다 — **반쯤**이다".replace("**", ""),
            xy=(2 + 0.0, res24["부트스트랩"][2]), xytext=(0.25, 0.42),
            fontsize=11.8, color="tab:orange", fontweight="bold",
            ha="left",
            arrowprops=dict(arrowstyle="->", color="tab:orange", lw=1.9))
ax.set_title("재표집이 고치는 것과 고치지 못하는 것", fontsize=13)
fig.suptitle("부트스트랩도 분산 앞에서는 반쯤만 듣는다", fontsize=15, y=0.975)
plt.tight_layout()
save(fig, ADV + "bootstrap_half_fixes_it.png")


# ════════════════════════════════════════════════════════════════════
# 26. bayesian_variance — 베이즈라고 분포 가정이 없는 것이 아니다
#
# 쪽의 그림 다섯이 사전 강도·두 구간·사후 요약을 모두 담는다. 들머리의
# **넷째 문단**만 그려져 있지 않다 — 「베이즈라고 분포 가정이 없는 것이
# 아니다. 여전히 정규 가능도를 쓰므로 비정규성 앞에서는 같은 처지다.」
#
# 「같은 처지」를 재려면 **포함률**을 보아야 한다. 확산 사전분포를 쓴
# 신용구간과 빈도주의 신뢰구간을 같은 비정규 자료에 걸면 두 곡선이
# 포개진 채로 함께 내려간다.
# ════════════════════════════════════════════════════════════════════
N26, REPS26 = 30, 20_000
r26 = np.random.default_rng(15_326)
POP26 = [("균등", -1.2, lambda m, n: r26.uniform(-np.sqrt(3), np.sqrt(3),
                                                 (m, n))),
         ("정규", 0.0, lambda m, n: r26.standard_normal((m, n))),
         ("t(10)", 1.0, lambda m, n: r26.standard_t(10, (m, n))
          * np.sqrt(8 / 10)),
         ("t(6)", 3.0, lambda m, n: r26.standard_t(6, (m, n))
          * np.sqrt(4 / 6)),
         ("지수", 6.0, lambda m, n: r26.exponential(1.0, (m, n)))]
A0, B0 = 0.001, 0.001          # 확산 사전분포
cov_freq, cov_bayes, g26 = [], [], []
for nm, g2, gen in POP26:
    d = gen(REPS26, N26)
    s2 = d.var(1, ddof=1)
    lo = (N26 - 1) * s2 / stats.chi2.ppf(0.975, N26 - 1)
    hi = (N26 - 1) * s2 / stats.chi2.ppf(0.025, N26 - 1)
    cov_freq.append(((lo <= 1.0) & (1.0 <= hi)).mean())
    an = A0 + (N26 - 1) / 2
    bn = B0 + (N26 - 1) * s2 / 2
    blo = stats.invgamma.ppf(0.025, an, scale=bn)
    bhi = stats.invgamma.ppf(0.975, an, scale=bn)
    cov_bayes.append(((blo <= 1.0) & (1.0 <= bhi)).mean())
    g26.append(g2)
print(f"\n[bayesian_variance] 확산 사전분포 (n = {N26}, 참 분산 1)")
for (nm, g2, _), a, b in zip(POP26, cov_freq, cov_bayes):
    print(f"  {nm:6s} 초과첨도 {g2:+5.1f}:  신뢰구간 {a:.4f} · "
          f"신용구간 {b:.4f}")

fig, ax = plt.subplots(figsize=(11.0, 5.8))
ax.axhline(0.95, color="0.2", lw=2.4, ls="--")
ax.plot(g26, cov_freq, "o-", color="tab:blue", lw=3.4, ms=14,
        label="빈도주의 95% 신뢰구간")
ax.plot(g26, cov_bayes, "s--", color="tab:red", lw=2.6, ms=10,
        label="확산 사전분포의 95% 신용구간")
for i in range(len(POP26)):
    ax.text(g26[i], cov_bayes[i] - 0.018, f"{cov_bayes[i]:.3f}",
            ha="center", va="top", fontsize=11, fontweight="bold",
            color="tab:red")
ax.set_xlabel("모집단의 초과첨도 (정규가 0)", fontsize=12)
ax.set_ylabel("참 분산을 담는 비율", fontsize=12)
ax.set_ylim(0.55, 1.02)
ax.legend(fontsize=11.8, loc="lower left")
ax.grid(alpha=0.25)
ax.text(4.9, 0.957, "약속한 0.95", ha="left", va="bottom", fontsize=11.5,
        color="0.2", fontweight="bold")
ax.annotate("두 곡선이 포개진 채 함께 내려간다 —\n"
            "사전분포를 퍼뜨려도 정규 가능도는 그대로다",
            xy=(4.2, (cov_freq[-1] + cov_bayes[-1]) / 2 + 0.02),
            xytext=(-1.0, 0.70), fontsize=12, color="0.2",
            fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="->", color="0.2", lw=2.0))
ax.set_title(f"같은 자료, 같은 표본크기 (n = {N26}) — 같은 처지다",
             fontsize=13)
fig.suptitle("베이즈라고 분포 가정이 없는 것이 아니다", fontsize=15,
             y=0.975)
plt.tight_layout()
save(fig, ADV + "bayes_inherits_the_assumption.png")
