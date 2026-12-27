"""10장 들머리 그림 두 장 (사후비교).

만드는 파일:
  ch10/post_hoc/img/correction_or_sample.png     보정 탓인가 표본 탓인가
  ch10/post_hoc/img/family_you_actually_searched.png 실제로 뒤진 가족

본문 그림이 들머리의 수를 이미 그리고 있는 쪽에서는 그 그림이 건드리지
않는 각만 골랐다. 까닭은 함수마다 적어 두었다.
"""

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
from scipy import stats

OUT = "docs/ch10/post_hoc/img/"


def save(fig, name):
    path = OUT + name
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def tukey_crit(k, df, alpha=0.05):
    return stats.studentized_range.ppf(1 - alpha, k, df) / np.sqrt(2)


# ════════════════════════════════════════════════════════════════════
def fig_correction_or_sample():
    """12.3 사후비교 — 놓친 쌍의 책임을 보정과 표본으로 가른다.

    쪽의 posthoc_thresholds 는 네 방법의 임계값을 집단 수에 따라 그리고,
    star_posthoc 상자는 다른 이야기를 따라간다. 여기서는 들머리의 셋째
    문단 --- **보정이 앗아간 몫은 0.128 이고 나머지 0.666 은 표본이
    작아서 없던 검정력** --- 을 그리고, 표본을 키우면 그 두 몫이 어떻게
    달라지는지 본다.
    """
    MU = np.array([10.0, 12.0, 15.0])
    SIG = 3.5          # 쪽의 들머리와 보기 2 가 쓰는 표준편차
    K = 3
    NS = np.array([15, 25, 40, 60, 100, 160])
    REPS = 6000
    rng = np.random.default_rng(1230)
    PAIR = (0, 1)                 # 참 차이가 2 인 가까운 쌍

    def rates(n, gen):
        df = K * (n - 1)
        q = tukey_crit(K, df)
        t_lsd = stats.t.ppf(0.975, df)
        hit_t = hit_l = 0
        for _ in range(REPS):
            y = gen.normal(MU[:, None], SIG, (K, n))
            m = y.mean(axis=1)
            msw = ((y - m[:, None]) ** 2).sum() / df
            se = np.sqrt(msw * 2 / n)
            t = abs(m[PAIR[0]] - m[PAIR[1]]) / se
            hit_t += t > q
            hit_l += t > t_lsd
        return hit_t / REPS, hit_l / REPS

    out = [rates(n, rng) for n in NS]
    pt = np.array([a for a, _ in out])
    pl = np.array([b for _, b in out])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    i0 = 0
    parts = [pt[i0], pl[i0] - pt[i0], 1 - pl[i0]]
    labs = [f"투키가 잡는다\n{parts[0]:.3f}",
            f"보정이 앗아간 몫\n{parts[1]:.3f}",
            f"표본이 작아 없던 검정력\n{parts[2]:.3f}"]
    cols = ["tab:blue", "tab:orange", "0.62"]
    left = 0.0
    for v, lab, c in zip(parts, labs, cols):
        ax1.barh([0], [v], left=left, height=0.5, color=c, alpha=0.9)
        ax1.text(left + v / 2, 0, lab, ha="center", va="center",
                 fontsize=11.5, fontweight="bold",
                 color="white" if c != "0.62" else "0.15")
        left += v
    ax1.set_xlim(0, 1)
    ax1.set_ylim(-0.8, 0.8)
    ax1.set_yticks([])
    ax1.set_xlabel("가까운 한 쌍을 잡아낼 확률", fontsize=11)
    ax1.set_title(f"집단당 {NS[i0]} · 참 차이 ${MU[1] - MU[0]:.0f}$ · "
                  f"표준편차 ${SIG:.1f}$ ({REPS:,} 번)", fontsize=12.5)
    ax1.grid(axis="x", alpha=0.25)
    ax1.text(0.5, -0.55, "보정을 통째로 버려도 열 번에 "
             f"{10 * (1 - pl[i0]):.0f} 번은 여전히 놓친다", ha="center",
             va="center", fontsize=11.5, fontweight="bold", color="0.15",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.94, edgecolor="0.5", lw=1.0))

    ax2.stackplot(NS, 100 * pt, 100 * (pl - pt), 100 * (1 - pl),
                  colors=cols, alpha=0.9,
                  labels=["투키가 잡는다", "보정이 앗아간 몫",
                          "표본이 작아 없던 검정력"])
    ax2.set_xscale("log")
    ax2.set_xticks(NS, [str(v) for v in NS])
    ax2.set_xticks([], minor=True)
    ax2.set_xlim(NS[0], NS[-1])
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("집단당 표본 크기 (로그 척도)", fontsize=11)
    ax2.set_ylabel("몫 (%)", fontsize=11)
    ax2.set_title("표본을 키우면 회색이 먼저 사라진다", fontsize=12.5)
    ax2.legend(fontsize=10.5, loc="center left", framealpha=0.95)
    ax2.grid(alpha=0.2)

    fig.suptitle("놓친 쌍의 책임은 보정에 있는가 표본에 있는가", fontsize=14,
                 y=1.0)
    plt.tight_layout()
    save(fig, "correction_or_sample.png")

    print(f"\n[사후비교] 참 평균 {MU.tolist()} · 표준편차 {SIG}")
    for n, a, b in zip(NS, pt, pl):
        print(f"  집단당 {n:>4d}  투키 {a:.3f}  LSD {b:.3f}  "
              f"보정의 몫 {b - a:.3f}  표본 탓 {1 - b:.3f}")


# ════════════════════════════════════════════════════════════════════
def fig_family_you_actually_searched():
    """12.3 본페로니와 셰페 — 자료를 보고 고르면 가족이 커진다.

    쪽의 scheffe_and_bonferroni 는 두 임계값이 비교 수에 따라 갈리는 모습을,
    scheffe_max_contrast 는 최대 대비를 다룬다. 여기서는 들머리의 둘째·셋째
    문단 --- **자료를 보고 고른다는 것은 가능한 모든 대비를 뒤진 것과
    같다** --- 를 재어 본다. 모든 평균이 같은 자료에서 「가장 커 보이는
    대비」를 고른 뒤 본페로니로 셋을 보정하면 약속이 깨지고, 셰페는
    지킨다.
    """
    K, N, REPS = 4, 8, 20000
    df = K * (N - 1)
    rng = np.random.default_rng(1232)

    m_pre = 3                                # 미리 정해 둔 비교 수
    t_bonf = stats.t.ppf(1 - 0.05 / (2 * m_pre), df)
    f_scheffe = (K - 1) * stats.f.ppf(0.95, K - 1, df)

    hit_pre = hit_post_b = hit_post_s = 0
    maxF = np.empty(REPS)
    for r in range(REPS):
        y = rng.normal(0, 1, (K, N))          # 모든 평균이 같다
        m = y.mean(axis=1)
        msw = ((y - m[:, None]) ** 2).sum() / df
        # 미리 정해 둔 비교 셋 (1-2, 1-3, 1-4)
        se = np.sqrt(msw * 2 / N)
        t_pre = np.abs(m[0] - m[1:]) / se
        hit_pre += (t_pre > t_bonf).any()
        # 자료를 보고 고른 「가장 커 보이는」 대비 --- 최대 F_L
        dev = m - m.mean()
        FL = N * (dev ** 2).sum() / msw       # 최대 대비의 F_L
        maxF[r] = FL
        hit_post_b += FL > t_bonf ** 2
        hit_post_s += FL > f_scheffe

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax1.hist(maxF, bins=90, color="0.68", alpha=0.9)
    ax1.axvline(t_bonf ** 2, color="tab:red", lw=2.6)
    ax1.axvline(f_scheffe, color="tab:blue", lw=2.6)
    ax1.text(t_bonf ** 2 - 0.3, ax1.get_ylim()[1] * 0.95,
             f"본페로니(비교 {m_pre} 개)\n임계값 {t_bonf ** 2:.2f}",
             ha="right", va="top", fontsize=10.5, color="tab:red",
             fontweight="bold")
    ax1.text(f_scheffe + 0.3, ax1.get_ylim()[1] * 0.95,
             f"셰페 임계값 {f_scheffe:.2f}", ha="left", va="top",
             fontsize=10.5, color="tab:blue", fontweight="bold")
    ax1.set_xlim(0, 22)
    ax1.set_xlabel("자료를 보고 고른 「가장 커 보이는」 대비의 $F_L$",
                   fontsize=11)
    ax1.set_ylabel("횟수", fontsize=11)
    ax1.set_title(f"모든 평균이 같은 자료 (집단 {K} · 각 {N} 개 · "
                  f"{REPS:,} 번)", fontsize=12)
    ax1.grid(axis="y", alpha=0.25)

    xs = np.arange(3)
    vals = [hit_pre / REPS, hit_post_b / REPS, hit_post_s / REPS]
    cols = ["0.62", "tab:red", "tab:blue"]
    ax2.bar(xs, [100 * v for v in vals], width=0.52, color=cols, alpha=0.9)
    for x_, v in zip(xs, vals):
        ax2.text(x_, 100 * v / 2, f"{100 * v:.1f}%", ha="center",
                 va="center", fontsize=14, fontweight="bold", color="white")
    ax2.axhline(5, color="0.2", ls="--", lw=1.8)
    ax2.set_xticks(xs, [f"미리 정해 둔 {m_pre} 개\n+ 본페로니",
                        "자료를 보고 고른 뒤\n+ 본페로니",
                        "자료를 보고 고른 뒤\n+ 셰페"], fontsize=10.5)
    ax2.set_ylim(0, 30)
    ax2.set_ylabel("거짓 기각이 하나라도 나올 확률 (%)", fontsize=11)
    ax2.set_title("약속한 $5\\%$ 를 지키는가", fontsize=12.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("무엇을 비교할지 언제 정했는지가 지켜야 할 가족의 크기를 "
                 "바꾼다", fontsize=13.5, y=1.0)
    plt.tight_layout()
    save(fig, "family_you_actually_searched.png")

    print(f"\n[본페로니·셰페] 집단 {K} · 각 {N} · 자유도 {df}")
    print(f"  본페로니 임계값 t = {t_bonf:.4f} (F 로는 {t_bonf ** 2:.4f}) · "
          f"셰페 임계값 F_L = {f_scheffe:.4f}")
    print(f"  미리 정해 둔 {m_pre} 개 + 본페로니  {100 * vals[0]:.2f}%")
    print(f"  자료를 보고 고른 뒤 + 본페로니      {100 * vals[1]:.2f}%")
    print(f"  자료를 보고 고른 뒤 + 셰페          {100 * vals[2]:.2f}%")


fig_correction_or_sample()
fig_family_you_actually_searched()
