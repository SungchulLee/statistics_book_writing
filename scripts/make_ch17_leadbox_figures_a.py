"""17장 들어가는 이야기 그림 — 첫 그룹 다섯.

  2. principle          횟수는 촘촘함을 정하고 닮음은 표본크기가 정한다
  3. resampling_method  표본을 바꿀 때와 횟수를 바꿀 때
  4. nonparametric      빠지는 36.8% 는 손실이 아니다
  6. percentile         포함확률 오차가 제곱근으로만 줄어든다
  7. basic              반사한 끝점은 있을 수 없는 값이 될 수 있다

만드는 파일:
  docs/ch17/bootstrap/img/b_versus_n.png
  docs/ch17/bootstrap/img/two_kinds_of_wobble.png
  docs/ch17/bootstrap/img/the_left_out_third.png
  docs/ch17/bootstrap_ci/img/error_shrinks_only_by_root_n.png
  docs/ch17/bootstrap_ci/img/mirror_can_leave_the_range.png
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
from scipy import stats

BOOT = "docs/ch17/bootstrap/img/"
CI = "docs/ch17/bootstrap_ci/img/"


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def boot_se(x, stat, B, rng):
    idx = rng.integers(0, len(x), (B, len(x)))
    return stat(x[idx], axis=1).std(ddof=1)


# ════════════════════════════════════════════════════════════════════
# 2. principle — 횟수는 촘촘함을, 닮음은 표본크기가 정한다
#
# 쪽의 bootstrap_world_analogy 가 두 세계를, recursive_resampling 이
# 되풀이 재표집을, jackknife_median 이 잭나이프의 실패를 그린다.
# 들머리의 **넷째 문단**은 그려져 있지 않다 — 「두 분포가 가장 벌어진
# 자리의 간격은 다시 뽑는 횟수를 아무리 키워도 줄지 않는다. 그 횟수는
# 흉내 낸 세계를 얼마나 촘촘히 훑었는지만 정하고, 그 세계가 현실과
# 얼마나 닮았는지는 **표본 크기**가 정하기 때문이다.」
#
# 그 말은 두 손잡이를 따로 돌려야 보인다 — 횟수 B 와 표본크기 n.
# ════════════════════════════════════════════════════════════════════
r2 = np.random.default_rng(17_002)
BS = [50, 200, 1000, 5000, 20000]
NS = [10, 20, 40, 80, 160]
TRUE_REPS = 60_000


def true_dist(n, m):
    x = r2.standard_normal((m, n))
    return np.median(x, axis=1)


def boot_dist(x, B):
    idx = r2.integers(0, len(x), (B, len(x)))
    return np.median(x[idx], axis=1)


# 표본 하나로 재면 그 표본이 어떤 것이냐에 따라 간격이 크게 흔들려
# n 의 효과가 묻힌다. 표본 여러 벌에 걸쳐 평균을 낸다.
SAMPLES = 25
gap_by_B, gap_by_n = [], []
xs_fixed = [r2.standard_normal(30) for _ in range(SAMPLES)]
td30 = true_dist(30, TRUE_REPS)
for B in BS:
    gs = [stats.ks_2samp(td30, boot_dist(x, B) - np.median(x)).statistic
          for x in xs_fixed]
    gap_by_B.append(float(np.mean(gs)))
for n in NS:
    td = true_dist(n, TRUE_REPS)
    gs = []
    for _ in range(SAMPLES):
        xs = r2.standard_normal(n)
        gs.append(stats.ks_2samp(
            td, boot_dist(xs, 20000) - np.median(xs)).statistic)
    gap_by_n.append(float(np.mean(gs)))
print("\n[principle] 두 손잡이를 따로 돌려 본다")
print("  횟수 B 를 키울 때 (표본은 30 개로 고정)")
for B, g in zip(BS, gap_by_B):
    print(f"    B = {B:6d}:  두 분포의 간격 {g:.4f}")
print("  표본크기 n 을 키울 때 (횟수는 20,000 으로 고정)")
for n, g in zip(NS, gap_by_n):
    print(f"    n = {n:4d}:  두 분포의 간격 {g:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True)
ax1.plot(BS, gap_by_B, "o-", color="tab:red", lw=3.2, ms=13)
ax1.set_xscale("log")
ax1.set_xticks(BS, [f"{b:,}" for b in BS])
ax1.set_xlabel("다시 뽑는 횟수 B (표본은 30 개로 고정)", fontsize=11.5)
ax1.set_ylabel("흉내 낸 세계와 참 세계의 간격", fontsize=11.5)
ax1.set_ylim(0, max(max(gap_by_B), max(gap_by_n)) * 1.25)
ax1.grid(alpha=0.25)
ax1.set_title("횟수를 사백 배로 키워도 줄지 않는다", fontsize=12.5)
ax1.annotate("횟수는 흉내 낸 세계를\n얼마나 촘촘히 훑었는지만 정한다",
             xy=(BS[-2], gap_by_B[-2]), xytext=(70, 0.06), fontsize=11.5,
             color="tab:red", fontweight="bold", ha="left",
             arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.9))

ax2.plot(NS, gap_by_n, "o-", color="tab:blue", lw=3.2, ms=13)
ax2.set_xscale("log")
ax2.set_xticks(NS, [str(n) for n in NS])
ax2.set_xlabel("표본크기 n (횟수는 20,000 으로 고정)", fontsize=11.5)
ax2.grid(alpha=0.25)
ax2.set_title("표본을 키우면 줄어든다", fontsize=12.5)
ax2.annotate("닮음을 정하는 것은 이쪽이다",
             xy=(NS[-2], gap_by_n[-2]), xytext=(12, 0.06), fontsize=11.5,
             color="tab:blue", fontweight="bold", ha="left",
             arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.9))

fig.suptitle("손잡이가 둘이고 서로 다른 것을 움직인다", fontsize=15, y=1.0)
plt.tight_layout()
save(fig, BOOT + "b_versus_n.png")


# ════════════════════════════════════════════════════════════════════
# 3. resampling_method — 표본을 바꿀 때와 횟수를 바꿀 때
#
# 쪽의 resampling_method_77 이 중앙값의 부트스트랩 분포 하나를 그린다.
# 들머리의 **셋째 문단**은 그려져 있지 않다 — 「중앙값의 부트스트랩
# 표준오차가 평균 684.9, 표준편차 60.4 로 흔들리고 평균의 것은 703.0,
# 표준편차 18.9 로 흔들린다. 평균 쪽의 흔들림은 거의 전부 되풀이
# 횟수에서 오므로 횟수를 키우면 줄지만, 중앙값 쪽은 키워도 남는다.」
# ════════════════════════════════════════════════════════════════════
r3 = np.random.default_rng(17_003)
N3, REPS3 = 5000, 300
SCALE3 = 54971 / np.log(2)
asym = SCALE3 / np.sqrt(N3)              # 지수꼴에서는 둘이 같다
BS3 = [100, 400, 1600, 6400]
sd_by_B = {"평균": [], "중앙값": []}
for B in BS3:
    se_m, se_md = [], []
    for _ in range(REPS3):
        x = r3.exponential(SCALE3, N3)
        se_m.append(boot_se(x, np.mean, B, r3))
        se_md.append(boot_se(x, np.median, B, r3))
    sd_by_B["평균"].append(np.std(se_m, ddof=1))
    sd_by_B["중앙값"].append(np.std(se_md, ddof=1))
print(f"\n[resampling_method] 이론 표준오차 {asym:.3f} (둘이 같다)")
for B, a, b in zip(BS3, sd_by_B["평균"], sd_by_B["중앙값"]):
    print(f"  B = {B:5d}:  표준오차 추정값의 흔들림 — "
          f"평균 {a:6.2f} · 중앙값 {b:6.2f}")

fig, ax = plt.subplots(figsize=(11.0, 5.8))
ax.plot(BS3, sd_by_B["평균"], "o-", color="tab:blue", lw=3.2, ms=13,
        label="평균의 표준오차")
ax.plot(BS3, sd_by_B["중앙값"], "s-", color="tab:red", lw=3.2, ms=12,
        label="중앙값의 표준오차")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(BS3, [f"{b:,}" for b in BS3])
ax.set_yticks([3, 10, 30, 60], ["3", "10", "30", "60"])
ax.set_xlabel("되풀이 횟수 B (로그 척도)", fontsize=12)
ax.set_ylabel("표준오차 추정값 자체가 흔들리는 폭 (로그 척도)",
              fontsize=12)
ax.legend(fontsize=11.8, loc="center left")
ax.grid(alpha=0.25, which="both")
ax.annotate("평균 쪽은 횟수를 키우면 줄어든다 —\n"
            "흔들림이 거의 전부 되풀이에서 오기 때문이다",
            xy=(BS3[-2], sd_by_B["평균"][-2]), xytext=(110, 4.2),
            fontsize=11.8, color="tab:blue", fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.9))
ax.annotate("중앙값 쪽은 키워도 바닥이 남는다 —\n"
            "자료가 가진 값이 성기기 때문이다",
            # 두 선 사이의 빈자리(오른쪽 아래)에 둔다 — 파란 선을 가리지 않게
            xy=(BS3[-1], sd_by_B["중앙값"][-1]), xytext=(6000, 48),
            fontsize=11.8, color="tab:red", fontweight="bold", ha="right",
            va="center",
            arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.9))
ax.set_title(f"소득꼴 자료 {N3:,} 개 · 표본을 바꿔 가며 {REPS3} 번",
             fontsize=13)
fig.suptitle("같은 수를 겨누는데 한쪽만 횟수로 고쳐진다", fontsize=15,
             y=0.975)
plt.tight_layout()
save(fig, BOOT + "two_kinds_of_wobble.png")


# ════════════════════════════════════════════════════════════════════
# 4. nonparametric — 빠지는 36.8% 는 손실이 아니다
#
# 쪽의 resample_pairs_vs_separate 가 들머리의 둘째·셋째 문단을 담는다.
# **넷째 문단**이 묻고 끝난다 — 「복원추출이라 한 번 뽑을 때 원래
# 관측값은 평균 63.2% 만 들어온다. 그러면 나머지는 손실인가, 아니면
# 쓸 데가 있는가.」 그 답(빠진 것으로 정직한 오차를 잰다)이 그려져 있지
# 않다.
# ════════════════════════════════════════════════════════════════════
r4 = np.random.default_rng(17_004)
NS4 = [5, 10, 20, 50, 100, 500, 2000]
inbag = []
for n in NS4:
    idx = r4.integers(0, n, (4000, n))
    inbag.append(np.mean([len(np.unique(row)) / n for row in idx]))
limit = 1 - 1 / np.e
print(f"\n[nonparametric] 한 번 뽑을 때 들어오는 비율 (극한 {limit:.4f})")
for n, v in zip(NS4, inbag):
    print(f"  n = {n:5d}: {v:.4f}")

# 빠진 것으로 재는 오차가 정직한지 — 들어온 것으로 재면 낙관적이다
N4B, REPS4 = 60, 600
in_err, oob_err, true_err = [], [], []
for _ in range(REPS4):
    x = r4.standard_normal(N4B)
    y = 1.5 * x + r4.standard_normal(N4B) * 1.0
    idx = r4.integers(0, N4B, N4B)
    xi, yi = x[idx], y[idx]
    b = np.polyfit(xi, yi, 3)
    oob = np.setdiff1d(np.arange(N4B), idx)
    in_err.append(np.mean((yi - np.polyval(b, xi)) ** 2))
    if len(oob):
        oob_err.append(np.mean((y[oob] - np.polyval(b, x[oob])) ** 2))
    xn = r4.standard_normal(4000)
    yn = 1.5 * xn + r4.standard_normal(4000)
    true_err.append(np.mean((yn - np.polyval(b, xn)) ** 2))
print(f"  3 차식을 맞췄을 때의 제곱오차 — 들어온 것 "
      f"{np.mean(in_err):.3f} · 빠진 것 {np.mean(oob_err):.3f} · "
      f"새 자료 {np.mean(true_err):.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
ax1.plot(NS4, inbag, "o-", color="tab:blue", lw=3.2, ms=13)
ax1.axhline(limit, color="tab:red", lw=2.4, ls="--")
ax1.text(NS4[-1], limit + 0.006, f"극한 {limit:.4f}", ha="right",
         va="bottom", fontsize=12, color="tab:red", fontweight="bold")
ax1.set_xscale("log")
ax1.set_xticks(NS4, [f"{n:,}" for n in NS4])
ax1.set_xlabel("표본크기 n (로그 척도)", fontsize=11.5)
ax1.set_ylabel("한 번 뽑을 때 들어오는 원래 관측값의 비율", fontsize=11.5)
ax1.set_ylim(0.6, 0.86)
ax1.grid(alpha=0.25)
ax1.set_title("n 이 커지면 금세 한 값으로 굳는다", fontsize=12.5)

bars = [np.mean(in_err), np.mean(oob_err), np.mean(true_err)]
ax2.bar(np.arange(3), bars, color=["tab:red", "tab:blue", "0.35"],
        width=0.55)
for i, v in enumerate(bars):
    ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom",
             fontsize=14, fontweight="bold")
ax2.set_xticks(np.arange(3),
               ["재표본에 들어온 것으로\n재면", "빠진 것으로\n재면",
                "새 자료로\n재면 (참값)"], fontsize=11.3)
ax2.set_ylabel("제곱오차", fontsize=11.5)
ax2.set_ylim(0, max(bars) * 1.3)
ax2.grid(axis="y", alpha=0.25)
ax2.set_title("빠진 것이 참값을 짚는다", fontsize=12.5)

fig.suptitle("빠지는 36.8% 는 손실이 아니라 채점지다", fontsize=15, y=1.0)
plt.tight_layout()
save(fig, BOOT + "the_left_out_third.png")


# ════════════════════════════════════════════════════════════════════
# 6. percentile — 포함확률 오차가 제곱근으로만 줄어든다
#
# 쪽의 percentile_invariance 가 두 척도를, league_table_ranks 가 순위표를
# 그린다. 들머리의 **마지막 문단**은 그려져 있지 않다 — 「이 방법의
# 포함확률 오차는 표본크기의 제곱근에 반비례해서만 줄고, 치우친
# 통계량에서는 명목 95% 가 실제로 85–90% 에 그친다.」
# ════════════════════════════════════════════════════════════════════
r6 = np.random.default_rng(17_006)
NS6 = [10, 20, 40, 80, 160, 320]
REPS6, B6 = 1200, 1200
cov6 = []
for n in NS6:
    hit = 0
    for _ in range(REPS6):
        x = r6.exponential(1.0, n)
        bx = x[r6.integers(0, n, (B6, n))]
        lo, hi = np.percentile(bx.mean(1), [2.5, 97.5])
        hit += lo <= 1.0 <= hi
    cov6.append(hit / REPS6)
err6 = 0.95 - np.array(cov6)
print("\n[percentile] 명목 95% 의 실제 포함확률 (지수 자료의 평균)")
for n, c, e in zip(NS6, cov6, err6):
    print(f"  n = {n:4d}: {c:.4f}  (모자란 양 {e:.4f} · "
          f"루트 n 배 {e * np.sqrt(n):.3f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
ax1.plot(NS6, cov6, "o-", color="tab:blue", lw=3.2, ms=13)
ax1.axhline(0.95, color="0.2", lw=2.4, ls="--")
ax1.set_xscale("log")
ax1.set_xticks(NS6, [str(n) for n in NS6])
ax1.set_xlabel("표본크기 n (로그 척도)", fontsize=11.5)
ax1.set_ylabel("명목 95% 구간이 참값을 담는 비율", fontsize=11.5)
ax1.set_ylim(min(cov6) - 0.03, 0.98)
ax1.grid(alpha=0.25)
ax1.text(NS6[0], 0.955, "명목 수준 0.95", ha="left", va="bottom",
         fontsize=11.5, color="0.2", fontweight="bold")
ax1.set_title("치우친 통계량에서 명목 수준에 못 미친다", fontsize=12.5)

ax2.plot(NS6, err6, "o-", color="tab:red", lw=3.2, ms=13,
         label="모자란 양")
ref = err6[0] * np.sqrt(NS6[0]) / np.sqrt(NS6)
ax2.plot(NS6, ref, "--", color="0.45", lw=2.4,
         label="제곱근에 반비례하는 기준선")
slope = np.polyfit(np.log(NS6), np.log(np.maximum(err6, 1e-6)), 1)[0]
print(f"  재어 본 기울기 {slope:.3f} (제곱근이면 -0.5)")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xticks(NS6, [str(n) for n in NS6])
ax2.set_yticks([0.005, 0.01, 0.03, 0.09], ["0.005", "0.01", "0.03",
                                           "0.09"])
ax2.set_xlabel("표본크기 n (로그 척도)", fontsize=11.5)
ax2.set_ylabel("0.95 에서 모자란 양 (로그 척도)", fontsize=11.5)
ax2.legend(fontsize=11.5, loc="upper right")
ax2.grid(alpha=0.25, which="both")
ax2.set_title("기준선과 나란하거나 조금 가파르다 — 어느 쪽이든 느리다",
              fontsize=12)
ax2.text(0.03, 0.06, "표본을 네 배로 늘려야\n모자란 양이 겨우 절반쯤 된다",
         transform=ax2.transAxes, ha="left", va="bottom", fontsize=11.5,
         color="0.2", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.42", fc="white", ec="0.7"))

fig.suptitle("척도를 고르지 않아도 되는 대신 치르는 값", fontsize=15,
             y=1.0)
plt.tight_layout()
save(fig, CI + "error_shrinks_only_by_root_n.png")


# ════════════════════════════════════════════════════════════════════
# 7. basic — 반사한 끝점은 있을 수 없는 값이 될 수 있다
#
# 쪽의 basic_is_a_mirror 가 두 구간을 그려 들머리의 첫·둘째 문단을
# 담는다. **셋째·넷째 문단**은 그려져 있지 않다 — 「뒤집어 얻은 끝점은
# 실제 재표본에서 계산된 값이 아니므로 통계량이 가질 수 없는 값이 될 수
# 있다」, 그리고 그 조건을 「부트스트랩 분포의 변동계수 0.510 이라는
# 경계로 못 박는다」.
#
# 경계 0.510 = 1/1.96 은 **부트스트랩 분포의** 변동계수 c* 에 대한 것이다.
# 쪽 보기 1 의 정의 그대로 부트스트랩 분포를 평균 θ̂, 표준편차 θ̂·c* 로
# 보므로 c* = (복제값의 표준편차) / θ̂ 다. 그래서 가로축을 자료의 변동계수가
# 아니라 이 c* 로 두어야 0.510 선을 그을 수 있다. 선은 정규근사가 주는
# **기준**이지 검정의 임계값이 아니다.
#
# 자료는 쪽 보기 1 의 모의실험을 그대로 다시 돌린다 — Exp(1), n = 10, 20,
# 30, 50, 벌마다 M = 200, B = 1000, seed 5. 난수를 같은 차례로 쓰므로
# 표본크기별 비율이 쪽의 출력(0.180 · 0.175 · 0.100 · 0.065)과 같고,
# 벌마다 c* 만 함께 적어 둔다.
# ════════════════════════════════════════════════════════════════════
r7 = np.random.default_rng(5)
NS7, M7, B7 = (10, 20, 30, 50), 200, 1000
CUT7 = 1 / stats.norm.ppf(0.975)          # 0.510
rows7 = []                                 # (n, c*, 하한 < 0)
for n in NS7:
    for _ in range(M7):
        x = r7.exponential(1.0, n)
        bsv = np.var(x[r7.integers(0, n, (B7, n))], axis=1, ddof=1)
        t = x.var(ddof=1)
        p = np.percentile(bsv, [2.5, 97.5])
        rows7.append((n, bsv.std(ddof=1) / t, (2 * t - p[1]) < 0))
n7 = np.array([r[0] for r in rows7])
c7 = np.array([r[1] for r in rows7])
g7 = np.array([r[2] for r in rows7])
print("\n[basic] 반사한 하한이 음수가 되는 비율 (쪽 보기 1 과 같은 돌림)")
for n in NS7:
    m = n7 == n
    print(f"  n = {n:3d}: {g7[m].mean():.3f}   c* > {CUT7:.3f} 인 벌 "
          f"{(c7[m] > CUT7).sum():3d}")
lo7, hi7 = c7 <= CUT7, c7 > CUT7
print(f"  c* <= {CUT7:.3f}: {g7[lo7].sum()} / {lo7.sum()} = "
      f"{g7[lo7].mean():.3f}")
print(f"  c* >  {CUT7:.3f}: {g7[hi7].sum()} / {hi7.sum()} = "
      f"{g7[hi7].mean():.3f}")
print(f"  음수가 된 벌의 가장 작은 c*: {c7[g7].min():.3f} · "
      f"음수가 안 된 벌의 가장 큰 c*: {c7[~g7].max():.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4),
                               gridspec_kw=dict(width_ratios=[1.25, 1]))
jit = np.random.default_rng(17_007).uniform(-0.28, 0.28, len(c7))
for j, n in enumerate(NS7):
    m = n7 == n
    ok, bad = m & ~g7, m & g7
    ax1.scatter(c7[ok], j + jit[ok], s=22, color="0.62", alpha=0.75,
                lw=0, label="하한 ≥ 0" if j == 0 else None)
    ax1.scatter(c7[bad], j + jit[bad], s=34, color="tab:red", lw=0,
                label="하한 < 0 (음의 분산)" if j == 0 else None)
    ax1.text(1.02, j, f"{g7[m].mean():.3f}", transform=ax1.get_yaxis_transform(),
             ha="left", va="center", fontsize=12, color="tab:red",
             fontweight="bold")
ax1.text(1.02, len(NS7) - 0.45, "음수 비율", transform=ax1.get_yaxis_transform(),
         ha="left", va="center", fontsize=11, color="tab:red")
ax1.axvline(CUT7, color="0.15", lw=2.2, ls="--")
ax1.set_yticks(range(len(NS7)), [f"n = {n}" for n in NS7], fontsize=11.5)
ax1.set_ylim(-0.5, len(NS7) + 0.05)
ax1.set_xlim(0.1, 0.92)
ax1.set_xlabel(r"부트스트랩 분포의 변동계수  $c^{*}$ = (복제값의 표준편차) / $\hat{\theta}$",
               fontsize=11.5)
ax1.legend(fontsize=11, loc="upper left", ncol=2, framealpha=0.95)
ax1.text(CUT7 + 0.008, len(NS7) - 0.3, f"기준 {CUT7:.3f}", ha="left",
         va="center", fontsize=11.5, color="0.15", fontweight="bold")
ax1.grid(axis="x", alpha=0.25)
ax1.set_title(f"Exp(1) 자료 {len(c7)} 벌 — 한 점이 한 벌의 부트스트랩",
              fontsize=12.5)

# 구간 끝을 기준에 맞춘다 — 한 막대가 선을 걸치지 않도록
edges = CUT7 + 0.1 * np.arange(-4, 5)
mid, rate, cnt = [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (c7 > a) & (c7 <= b)
    if m.sum():
        mid.append((a + b) / 2)
        rate.append(g7[m].mean())
        cnt.append(m.sum())
print("  c* 구간별: " + " ".join(f"{x:.2f}:{r:.2f}({k})" for x, r, k in zip(mid, rate, cnt)))
ax2.bar(mid, rate, width=0.085,
        color=["tab:red" if x > CUT7 else "0.6" for x in mid])
for x, r, k in zip(mid, rate, cnt):
    ax2.text(x, r + 0.02, f"{r:.2f}\n({k}벌)", ha="center", va="bottom",
             fontsize=9.8)
ax2.axvline(CUT7, color="0.15", lw=2.2, ls="--")
ax2.text(CUT7 - 0.015, 0.93, f"기준 {CUT7:.3f}\n= 1/1.96", ha="right",
         va="top", fontsize=11.5, color="0.15", fontweight="bold")
ax2.set_xlim(0.1, 0.92)
ax2.set_ylim(0, 1.12)
ax2.set_xlabel(r"$c^{*}$ 의 구간 (폭 0.1, 끝을 기준에 맞췄다)", fontsize=11.5)
ax2.set_ylabel("분산의 하한이 음수가 된 비율", fontsize=11.5)
ax2.grid(axis="y", alpha=0.25)
ax2.set_title(f"왼쪽 {g7[lo7].sum()}/{lo7.sum()} · 오른쪽 "
              f"{g7[hi7].sum()}/{hi7.sum()}", fontsize=12.5)

fig.suptitle("반사는 공짜가 아니다 — 경계를 정하는 것은 부트스트랩 분포의 "
             "변동계수다", fontsize=15, y=1.0)
plt.tight_layout()
save(fig, CI + "mirror_can_leave_the_range.png")
