r"""분산 추정이 흔들리면 눈금이 흔들린다 — 정규화 층이 배치를 떠난 까닭.

이 쪽 개요가 「분산 추정값은 평균 추정값보다 훨씬 심하게 요동친다」로 시작한다.
신경망의 **정규화 층**은 그 자리에서 잰 분산(분모 $m$)으로 값을 나눈다. 그러면 나누는 눈금 자체가
표본마다 달라진다 — 몇 개로 재느냐가 전부다.

① $S$ 의 상대표준편차는 $1/\sqrt{2(n-1)}$ 쯤이다. $\bar X$ 쪽과 견준다.
② 학습 때 정규화는 분모 $m$(편향 분산)이라 배치 안 분산이 정확히 1 이다.
   추론용 이동평균에는 불편 분산(분모 $m-1$)을 쌓는다 — 편향 분산을 쌓았다면
   $(m-1)/m$ 배로 줄어든다.
③ 축을 바꾸면 $n$ 이 바뀐다 — 배치 $8$ 개와 특징 $1{,}024$ 개의 차이.

만드는 파일: docs/ch05/applications/img/batchnorm_variance.png
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

RNG = np.random.default_rng(0)
REP = 200_000

# === ① S 와 X_bar 의 흔들림 =========================================
NS = np.array([2, 3, 4, 8, 16, 32, 64, 128, 256, 1024])
print("① 정규모집단에서 n 개로 잰 눈금이 얼마나 흔들리는가")
print(f"{'n':>7}{'S 의 상대 sd':>14}{'1/sqrt(2(n-1))':>17}{'X_bar 의 sd':>14}")
RSD_S, RSD_M = [], []
for n in NS:
    x = RNG.standard_normal((REP, n))
    s = x.std(axis=1, ddof=1)
    RSD_S.append(float(s.std() / s.mean()))
    RSD_M.append(float(x.mean(axis=1).std()))
    print(f"{n:>7}{RSD_S[-1]:>14.4f}{1 / np.sqrt(2 * (n - 1)):>17.4f}"
          f"{RSD_M[-1]:>14.4f}")
print("   n = 2 에서 눈금이 표본마다 60% 넘게 흔들린다. "
      "n = 1024 라야 2% 로 내려온다.")

# === ② 두 분모 =======================================================
# 배치정규화(Ioffe & Szegedy 2015, 알고리즘 1)와 PyTorch BatchNorm 의 학습 모드는
# 배치 분산을 분모 m(편향 분산)으로 계산해 정규화한다. 그러면 sum z^2 = m 이 항등식이라
# 배치 안 분산이 정확히 1 이고 |z| <= sqrt(m-1) 이다.
print("\n② 같은 값을 배치 통계로 정규화하면 (분모 m 대 m-1)")
MS = [2, 4, 8, 16, 32, 64, 256]
for m in MS:
    x = RNG.standard_normal((REP, m))
    d = x - x.mean(axis=1, keepdims=True)
    z0 = d / x.std(axis=1, ddof=0, keepdims=True)
    z1 = d / x.std(axis=1, ddof=1, keepdims=True)
    print(f"   m = {m:>3} : sd(분모 m) {np.sqrt((z0[:, 0] ** 2).mean()):.4f}"
          f"  sd(분모 m-1) {np.sqrt((z1[:, 0] ** 2).mean()):.4f}"
          f"  최대 |z| {np.abs(z0).max():.4f} (한계 {np.sqrt(m - 1):.4f})")

# 추론용 이동평균: PyTorch 는 running_var 에 불편 분산(분모 m-1)을 momentum 0.1 로 쌓는다.
# 편향 분산을 쌓았다면 (m-1)/m 배로 줄어든다.
print("\n② 이동평균에 쌓인 분산 / sigma^2 (sigma^2 = 4, momentum 0.1, 300 걸음)")
SIG2, MOM, STEPS, R = 4.0, 0.1, 300, 4000
RV_U, RV_B = [], []
for m in MS:
    x = RNG.normal(0.0, np.sqrt(SIG2), (STEPS, R, m))
    vu = x.var(axis=2, ddof=1)
    vb = x.var(axis=2, ddof=0)
    ru = np.ones(R)
    rb = np.ones(R)
    for t in range(STEPS):
        ru = (1 - MOM) * ru + MOM * vu[t]
        rb = (1 - MOM) * rb + MOM * vb[t]
    RV_U.append(float(ru.mean() / SIG2))
    RV_B.append(float(rb.mean() / SIG2))
    print(f"   m = {m:>3} : 불편 {RV_U[-1]:.4f}   편향 {RV_B[-1]:.4f}"
          f"   (m-1)/m = {(m - 1) / m:.4f}")

# === ③ 축을 바꾸면 n 이 바뀐다 =======================================
print("\n③ 같은 공식을 어느 축에 거느냐")
CASES = [("배치 $2$", 2), ("배치 $8$", 8), ("배치 $32$", 32),
         ("특징 $256$", 256), ("특징 $1{,}024$", 1024)]
BAR = []
for nm, n in CASES:
    r = 1 / np.sqrt(2 * (n - 1))
    BAR.append(r)
    print(f"   {nm.replace('$', '').replace('{,}', ','):>12} : "
          f"눈금의 상대 sd {100 * r:>6.2f}%")
print("   같은 식인데 n 이 배치 크기냐 특징 수냐에 따라 자릿수가 달라진다.")

# === 그림 ============================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.2))
C_S, C_M, C_L = "#d62728", "#1f77b4", "#2ca02c"

ax1.loglog(NS, RSD_S, "o", color=C_S, ms=9, label="$S$ 의 상대 표준편차")
ax1.loglog(NS, 1 / np.sqrt(2 * (NS - 1)), "-", color="#333333", lw=2.0,
           label="$1/\\sqrt{2(n-1)}$")
ax1.loglog(NS, RSD_M, "s--", color=C_M, lw=2.0, ms=7,
           label="$\\bar X$ 의 표준편차 ($1/\\sqrt{n}$)")
ax1.set_xlabel("몇 개로 재는가 ($n$)")
ax1.set_ylabel("흔들리는 정도")
ax1.set_xticks([1, 10, 100, 1000])
ax1.set_xticklabels(["$1$", "$10$", "$10^{2}$", "$10^{3}$"])
ax1.set_yticks([0.01, 0.1, 1])
ax1.set_yticklabels(["$1\\%$", "$10\\%$", "$100\\%$"])
ax1.minorticks_off()
ax1.set_title("① 척도는 평균보다 심하게 흔들린다", fontsize=12)
ax1.legend(loc="lower left", fontsize=10)
ax1.grid(alpha=0.25)

MSA = np.array(MS)
mm = np.geomspace(2, 256, 200)
ax2.semilogx(MSA, RV_U, "o-", color=C_L, lw=2.6, ms=9,
             label="불편 분산(분모 $m-1$)을 쌓음 — PyTorch")
ax2.semilogx(MSA, RV_B, "s", color=C_S, ms=8,
             label="편향 분산(분모 $m$)을 쌓았다면")
ax2.semilogx(mm, (mm - 1) / mm, "-", color=C_S, lw=1.6, alpha=0.7,
             label="$(m-1)/m$")
ax2.set_xlabel("배치 크기 $m$")
ax2.set_ylabel("이동평균에 쌓인 분산 $\\div\\ \\sigma^2$")
ax2.set_xticks([2, 10, 100])
ax2.set_xticklabels(["$2$", "$10$", "$10^{2}$"])
ax2.minorticks_off()
ax2.set_ylim(0.4, 1.12)
ax2.annotate(f"$m = 2$ 에서 ${RV_B[0]:.2f}$", xy=(2, RV_B[0]),
             xytext=(4.5, 0.47), fontsize=10.5, color=C_S,
             arrowprops=dict(arrowstyle="->", color=C_S, lw=1.1))
ax2.set_title("② 추론용 분산은 $m-1$ 로 쌓는다", fontsize=12)
ax2.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=9.5)
ax2.grid(alpha=0.25)

cols = [C_S, C_S, C_S, C_L, C_L]
ax3.bar(range(len(CASES)), [100 * b for b in BAR], 0.58, color=cols)
for i, b in enumerate(BAR):
    ax3.text(i, 100 * b * 1.15, f"${100 * b:.2f}\\%$", ha="center",
             fontsize=10.5)
ax3.set_yscale("log")
ax3.set_xticks(range(len(CASES)))
ax3.set_xticklabels([c[0] for c in CASES], fontsize=10)
ax3.set_ylabel("척도의 상대 표준편차")
ax3.set_yticks([1, 10, 100])
ax3.set_yticklabels(["$1\\%$", "$10\\%$", "$100\\%$"])
ax3.minorticks_off()
ax3.set_ylim(1.2, 180)
ax3.set_title("③ 같은 식, 다른 축", fontsize=12)
ax3.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = "docs/ch05/applications/img/batchnorm_variance.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("\nsaved", out)
