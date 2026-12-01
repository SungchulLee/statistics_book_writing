# 스트립 그림과 스웜 그림

## 개요

아래 보기 1 의 세 집단 가운데 B 와 C 는 중앙값이 $6.90$ 과 $6.80$ 으로 거의 같고 상자의 높이도 $1.28$ 대 $0.95$ 로 $1.35$ 배밖에 차이 나지 않는다. 그런데 표준편차는 $1.47$ 대 $0.82$ 로 $1.79$ 배, 전체 범위는 $5.79$ 대 $3.05$ 로 $1.90$ 배다. 상자는 가운데 절반만 보는 그릇이라 꼬리에서 벌어지는 차이를 줄여 보여 주고, 두 집단이 각각 $18$ 개뿐이라는 사실은 아예 말하지 않는다. 점을 그대로 찍으면 그 셋이 한꺼번에 보인다. 그렇다면 점은 몇 개까지 찍을 수 있는가.

상자그림(box plot)은 다섯 개의 숫자로 분포를 요약한다. 요약은 강력하지만 **요약은 버리는 것이 있다.** 앤스컴의 4중주가 보여 준 대로, 같은 요약통계량 뒤에 전혀 다른 자료가 숨어 있을 수 있다.

**스트립 그림**과 **스웜 그림**은 원자료 점을 그대로 찍는다. 상자그림 위에 겹쳐 놓으면 요약과 원자료를 한 그림에서 볼 수 있다.

---

## 1. 세 가지를 나란히 놓고 본다

같은 자료를 상자그림만, 스트립 그림만, 상자+스웜으로 그려 비교한다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 스트립·스웜·상자그림 견주기, 그리고 스웜이 무너지는 자리. 세 집단에서 각 $18$개를 뽑아 세 가지로 그린다.

**(1)** 세 그림을 나란히 그리고, **상자그림만으로는 알 수 없는 것**을 수치와 함께 적으시오.

**(2)** 스웜 그림의 가로 폭이 무엇으로 정해지는지 유도하고, 표본 크기 $n$이 얼마를 넘으면 범주 폭이 모자라 배치가 무너지는지 가늠하시오. $n$을 키워 가며 폭을 재어 확인하시오.

</div>

??? success "풀이"

    **(1) 세 그림을 나란히.**

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 그림에 한글을 쓰므로 한글 글꼴을 지정한다. 후보를 늘어놓으면 matplotlib 가
    # 설치된 첫 번째를 집으므로, 리눅스('NanumGothic')·맥('Apple SD Gothic Neo')·
    # 윈도우('Malgun Gothic')에서 코드를 고치지 않고 그대로 돌릴 수 있다.
    # 글꼴을 바꾸면 마이너스 기호가 깨지므로 unicode_minus 도 함께 꺼 준다.
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams['axes.unicode_minus'] = False

    rng = np.random.default_rng(1)

    # 세 집단, 각 18개. B와 C는 평균이 비슷하고(7.0 vs 6.9) 산포도 같게(σ = 1.2) 뽑는다.
    # 표본에서 보이는 산포 차이는 표집 변동이다.
    rows = []
    for g, mu in zip(['A', 'B', 'C'], [5, 7, 6.9]):
        for v in rng.normal(mu, 1.2, 18):
            rows.append({'group': g, 'value': v})
    d = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)

    # (1) 상자그림만: 다섯 숫자 요약
    sns.boxplot(data=d, x='group', y='value', ax=axes[0], color='lightgray')
    axes[0].set_title("상자그림만")

    # (2) 스트립 그림: 원자료 점만. jitter가 가로로 흔들어 중첩을 푼다.
    #     jitter=0.25 는 범주 폭의 ±25% 범위에서 무작위로 민다는 뜻
    sns.stripplot(data=d, x='group', y='value', ax=axes[1], jitter=0.25, alpha=.7)
    axes[1].set_title("스트립 그림 (지터)")

    # (3) 상자 + 스웜: 요약과 원자료를 겹친다.
    #     showfliers=False 로 상자그림의 이상치 점을 끈다.
    #     끄지 않으면 같은 점이 두 번(상자의 이상치 + 스웜의 점) 그려진다.
    sns.boxplot(data=d, x='group', y='value', ax=axes[2],
                color='lightgray', showfliers=False)
    sns.swarmplot(data=d, x='group', y='value', ax=axes[2], size=4)
    axes[2].set_title("상자 + 스웜")

    for a in axes:
        a.set_xlabel("집단")
    axes[0].set_ylabel("값")

    plt.tight_layout()
    plt.show()

    print("n per group:", d.groupby('group').size().to_dict())
    print(d.groupby('group')['value'].agg(['mean', 'median', 'std']).round(2))
    ```

    출력:

    ```
    n per group: {'A': 18, 'B': 18, 'C': 18}
           mean  median   std
    group
    A      5.12    5.37  0.70
    B      7.01    6.90  1.47
    C      6.63    6.80  0.82
    ```

    ![스트립 그림과 스웜 그림](./img/strip_swarm.png)

    **왼쪽(상자그림만).** B가 가장 높고 A가 가장 낮다. B에 이상치(outlier) 하나가 아래쪽에 있다. 여기까지가 전부다.

    **가운데(스트립 그림).** 각 집단이 18개라는 것이 눈에 보인다. 상자그림에서는 알 수 없던 사실이다. B의 점들이 아래쪽 3.7부터 위쪽 9.5까지 넓게 흩어져 있고, C는 4.9에서 8.0 사이로 훨씬 좁게 뭉쳐 있다.

    **오른쪽(상자+스웜).** 둘을 합쳤다. 상자가 중심과 사분위수(quartile)를 알려 주고, 점들이 실제 분포와 표본 크기를 알려 준다.

    **상자그림이 가린 것을 수로 적으면 이렇다.** B와 C는 중앙값이 $6.90$과 $6.80$으로 거의 같고 상자의 높이(사분위범위(interquartile range))도 $1.28$과 $0.95$로 $1.35$배밖에 차이가 나지 않는다. 그런데 실제 산포는 그보다 훨씬 다르다. 표준편차가 $1.47$ 대 $0.82$로 $1.79$배, 전체 범위가 $5.79$ 대 $3.05$로 $1.90$배다. **상자는 가운데 절반만 보는 그릇이라 꼬리에서 벌어지는 차이를 줄여 보여 준다.** 그리고 상자그림은 $n$을 전혀 말해 주지 않는다. 여기서는 $18$개씩이라 이 정도 차이는 우연일 수도 있는데, 상자만 보면 그 판단에 필요한 $n$을 알 길이 없다.

    **(2) 스웜의 가로 폭은 어디서 오는가.** 스웜은 표식이 서로 겹치지 않도록 점을 좌우로 민다. 표식의 지름을 자료 단위로 세로 $d_y$, 가로 $d_x$라 하자. 세로로 $d_y$ 안에 있는 점들은 서로 겹칠 수 있으므로 **모두 좌우로 갈라서야** 한다. 높이 $d_y$ 짜리 띠 안에 점이 $m$개 들어 있으면 그 띠가 차지하는 가로 폭은 $m\,d_x$, 곧 **반폭이 $m\,d_x/2$** 다.

    $$
    \text{반폭}(y) \;\approx\; \frac{d_x}{2}\,m(y),
    \qquad m(y) \;\approx\; n f(y)\, d_y
    $$

    이 두 줄에서 세 가지가 따라 나온다.

    - **스웜은 눕혀 놓은 히스토그램이다.** 띠 높이 $d_y$가 구간 폭이고 점 하나가 막대 한 칸이다. 그런데 그 구간 폭을 정한 것은 자료도 통계도 아니고 **표식의 크기**다. 바이올린의 대역폭이 모양을 정하듯, 스웜은 `size=` 가 모양을 정한다.
    - **폭은 $n$에 비례한다.** $m \propto n$ 이므로 표본을 두 배로 하면 모든 띠의 폭이 두 배가 된다. 분포가 바뀌지 않아도 그렇다.
    - **그래서 반드시 한계에 부딪힌다.** 범주 하나에 주어진 폭은 $W = 0.8$(seaborn 기본값)이므로 한 띠에 들어갈 수 있는 점은 $W/d_x$개뿐이다. 아래 코드처럼 자료가 표준정규분포를 따르면 가장 붐비는 띠는 봉우리 $f(0) = 1/\sqrt{2\pi}$ 자리이므로

    $$
    n^{*} \;\approx\; \frac{W}{d_x}\cdot\frac{1}{f(0)\,d_y} = \frac{W}{d_x\,d_y}\sqrt{2\pi}
    $$

    를 넘으면 배치가 무너진다. **$n^{*}$ 는 자료가 아니라 그림의 치수가 정한다.**

    아래 코드는 $d_y, d_x$ 를 실제로 재고 위 두 식을 확인한다. 배치는 `fig.canvas.draw()` 가 불릴 때 확정되므로 경고를 잡으려면 `draw()` 를 경고 수집 블록 **안에** 두어야 한다.

    ```python
    import warnings

    SIZE = 4.0                       # 표식 지름 (포인트)
    rng2 = np.random.default_rng(7)


    def swarm_geometry(n, ax=None):
        """스웜을 그리고 (점 좌표, 표식 지름 dy, dx, 놓지 못한 비율) 을 돌려준다."""
        y = rng2.normal(0, 1, n)
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(5, 5))
        else:
            fig = ax.figure
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sns.swarmplot(x=np.zeros(n), y=y, ax=ax, size=SIZE)
            ax.set_ylim(-4, 4)
            fig.canvas.draw()        # 배치는 그리는 순간에 확정된다
            pct = [str(m.message).split('%')[0] for m in caught
                   if "cannot be placed" in str(m.message)]
        bb = ax.get_window_extent()
        d_px = SIZE * fig.dpi / 72                  # 표식 지름 (픽셀)
        dy = d_px * 8.0 / bb.height                 # 세로 자료 단위로
        dx = d_px * 1.0 / bb.width                  # 가로 자료 단위로
        off = np.asarray(ax.collections[0].get_offsets())
        if own:
            plt.close(fig)
        # 여러 패널이면 draw() 가 앞 패널도 다시 배치해 그 경고까지 다시 나온다.
        # 이 패널이 마지막에 그려지므로 마지막 경고가 이 패널의 것이다.
        return off, dy, dx, (pct[-1] if pct else None)


    print(f"{'n':>6} {'붐빈 띠 m':>9} {'m 예측':>7} {'반폭 예측':>9} {'반폭 실제':>9} "
          f"{'울타리 점':>9} {'놓지 못함':>9}")
    for n in [50, 100, 200, 400, 800, 1600, 3200]:
        off, dy, dx, pct = swarm_geometry(n)
        ys, w = off[:, 1], np.abs(off[:, 0])
        band = np.digitize(ys, np.arange(-4, 4 + dy, dy))   # 띠 높이 = 표식 지름
        m = max((band == k).sum() for k in np.unique(band))
        m_pred = n * dy / np.sqrt(2 * np.pi)                # n f(0) dy
        pile = int((np.abs(w - 0.4) < 1e-9).sum())
        print(f"{n:6d} {m:9d} {m_pred:7.1f} {m * dx / 2:9.4f} {w.max():9.4f} "
              f"{pile:9d} {(pct + '%') if pct else '-':>9}")

    print(f"\n표식 지름: 세로 dy = {dy:.4f},  가로 dx = {dx:.4f} (자료 단위)")
    print(f"한 띠에 들어가는 점의 한계 = 0.8/dx = {0.8 / dx:.1f} 개")
    print(f"가운데 띠가 그만큼 차는 n* = {0.8 / dx / (dy / np.sqrt(2 * np.pi)):.0f}")

    # n 이 커질수록 스웜이 어떻게 무너지는지 눈으로 본다. 패널이 좁으므로
    # 위 표(가로 5인치)보다 더 일찍 무너진다.
    rng2 = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    print()
    for k, (ax, n) in enumerate(zip(axes, [200, 800, 3200])):
        off, dy, dx, pct = swarm_geometry(n, ax=ax)
        print(f"패널 n={n:4d}: dx = {dx:.4f},  한 띠의 한계 = {0.8 / dx:4.1f} 개,  "
              f"놓지 못함 {pct if pct else '0'}%")
        ax.axvline(-0.4, color="#D32F2F", ls=":", lw=1.2)
        ax.axvline(0.4, color="#D32F2F", ls=":", lw=1.2)
        ax.set_xlim(-0.55, 0.55)
        ax.set_title(f"n = {n}" + (f"  (놓지 못함 {pct}%)" if pct else ""), fontsize=11)
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        if k:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False)
    axes[0].set_ylabel("값")
    plt.tight_layout()
    plt.show()
    ```

    출력:

    ```
         n    붐빈 띠 m    m 예측     반폭 예측     반폭 실제     울타리 점     놓지 못함
        50         7     2.3    0.0502    0.0602         0         -
       100         8     4.6    0.0573    0.0607         0         -
       200        17     9.2    0.1219    0.1347         0         -
       400        25    18.4    0.1792    0.2465         0         -
       800        40    36.8    0.2867    0.3240         0         -
      1600        82    73.7    0.5878    0.4000       161     10.1%
      3200       158   147.4    1.1326    0.4000      1292     40.4%

    표식 지름: 세로 dy = 0.1154,  가로 dx = 0.0143 (자료 단위)
    한 띠에 들어가는 점의 한계 = 0.8/dx = 55.8 개
    가운데 띠가 그만큼 차는 n* = 1212

    패널 n= 200: dx = 0.0244,  한 띠의 한계 = 32.8 개,  놓지 못함 0%
    패널 n= 800: dx = 0.0244,  한 띠의 한계 = 32.8 개,  놓지 못함 17.0%
    패널 n=3200: dx = 0.0244,  한 띠의 한계 = 32.8 개,  놓지 못함 66.4%
    ```

    ![표본이 커질수록 스웜이 범주 폭에 막힌다](./img/strip_swarm_saturation.png)

    **반폭 공식이 맞는다.** $m\,d_x/2$ 로 예측한 반폭과 실제 반폭이 $n = 100$에서 $0.0573$ 대 $0.0607$, $n = 200$에서 $0.1219$ 대 $0.1347$, $n = 800$에서 $0.2867$ 대 $0.3240$ 이다. 이 세 $n$ 에서 실제가 $6\sim 13\%$ 크고, 배치가 무너지기 전의 나머지 두 줄($n = 50$, $400$)에서는 $20\%$, $38\%$ 로 더 벌어진다. 무너지기 전의 다섯 줄 모두에서 실제가 예측보다 크다($n = 1600$, $3200$ 은 아래에서 따로 본다). 점이 자기 띠의 이웃뿐 아니라 **위아래 띠의 이웃도 피해야** 하므로 완전히 한 줄로 채우지는 못하기 때문이다. 근사식은 방향이 맞고 크기도 대체로 맞는다.

    **붐빈 띠의 점 개수도 맞는다.** $m \approx n f(0) d_y$ 가 예측한 값과 실제가 $n = 800$에서 $36.8$ 대 $40$, $n = 1600$에서 $73.7$ 대 $82$, $n = 3200$에서 $147.4$ 대 $158$ 이다. 실제가 조금 큰 것은 당연하다 — $m$은 여러 띠 가운데 **최댓값**이고 근사식은 **평균**이기 때문이다. $n$이 작은 $50, 100$에서 $7$ 대 $2.3$, $8$ 대 $4.6$ 으로 크게 어긋나는 것도 같은 이유다. 띠마다 점이 몇 개뿐이면 최댓값이 평균의 몇 배가 된다.

    **그리고 예측한 자리에서 정확히 무너진다.** 한 띠에 들어갈 수 있는 점은 $0.8/d_x = 55.8$개다. $n = 800$ 에서 붐빈 띠는 $40$개로 아직 들어가고, $n = 1600$ 에서 $82$개가 되어 넘친다. $n^{*} = 1212$ 라는 근사가 $800$과 $1600$ 사이를 정확히 짚었다.

    **넘치면 어떻게 되는가.** 반폭이 $0.4000$ 에서 **딱 멈춘다.** $n = 1600$ 과 $3200$ 에서 소수 넷째 자리까지 $0.4000$ 이다. 범주 폭의 절반이다. 자리를 못 찾은 점은 사라지지 않고 그 **울타리에 그대로 쌓인다.** $n = 1600$ 에서 $161$개, $n = 3200$ 에서 $1292$개가 $\lvert x\rvert = 0.4$ 에 정확히 놓였고, 이 수는 seaborn 이 경고로 알려 준 $10.1\%$, $40.4\%$ 와 정확히 맞는다($161/1600 = 10.06\%$, $1292/3200 = 40.4\%$). 그림 오른쪽 패널의 양 끝에 보이는 짙은 세로줄이 그 무더기다.

    **이것이 스웜의 거짓말이다.** 폭이 밀도를 나타낸다는 약속이 깨졌는데도 그림은 여전히 "폭"을 보여 준다. 가운데 구간의 폭이 위아래로 고르게 같은 것은 그 구간의 밀도가 고르기 때문이 아니라 **더 넓어질 자리가 없어서**다. $n = 3200$ 패널은 밀도가 아니라 사각형을 그린다.

    끝으로 그림의 세 패널은 같은 $n$에서도 표(가로 $5$인치)보다 더 일찍 무너졌다. 놓지 못한 비율이 $n = 800$ 에서 $17.0\%$(표는 $0$), $n = 3200$ 에서 $66.4\%$(표는 $40.4\%$)다. 패널이 좁아 $d_x$가 $0.0143$ 에서 $0.0244$ 로 커졌고 한 띠의 한계가 $55.8$개에서 $32.8$개로 줄었기 때문이다. **같은 자료라도 그림을 좁게 그리면 더 빨리 거짓말을 시작한다.**

---

## 2. 스트립과 스웜의 차이

둘 다 원자료를 점으로 찍는데, **중첩을 푸는 방식**이 다르다.

| | 중첩 해소 방식 | 성질 |
|:---|:---|:---|
| **스트립 그림** (`stripplot`) | 가로로 **무작위**하게 민다(지터) | 실행할 때마다 점 위치가 달라진다. 점이 많아도 그려진다. |
| **스웜 그림** (`swarmplot`) | 가로로 **결정적**으로 밀어 겹치지 않게 배치 | 실행 결과가 항상 같다. 점이 많으면 옆으로 너무 퍼지거나 경고가 난다. |

스웜 그림의 모양 자체가 정보다. **가로 폭이 그 값 근처의 밀도에 비례**하므로, 바이올린 그림과 비슷하게 분포의 모양을 보여 준다. 위 그림 오른쪽에서 스웜이 가장 넓게 벌어지는 자리는 **A의 5.4–5.7 부근**으로, 그 좁은 높이 안에 점 일곱 개가 들어 있다. A의 표준편차가 0.70으로 셋 중 가장 작아 점이 가장 빽빽하게 모이기 때문이다. 반대로 가장 퍼진 B는 어느 높이에서도 점이 셋을 넘지 않아 스웜이 가늘다. **가로 폭은 집단의 산포가 아니라 그 값 근처의 밀도를 나타낸다**는 점에 주의하라.

!!! tip "언제 무엇을 쓰는가"
    - **$n \lesssim 30$**: 스웜 그림. 점이 겹치지 않고 예쁘게 배치되며 모양도 보인다.
    - **$n$이 30~수백**: 스트립 그림 + 투명도(`alpha`). 스웜은 옆으로 너무 퍼진다.
    - **$n$이 수백 이상**: 점 찍기를 포기하고 **바이올린 그림**이나 상자그림으로 간다. 점이 너무 많으면 원자료를 보여 준다는 이점 자체가 사라진다.

    seaborn의 `swarmplot`은 점을 겹치지 않게 배치할 수 없으면 `UserWarning`을 낸다. 이때 점이 **사라지는 것은 아니고**(모든 점이 그려진다) 서로 겹쳐서 놓인다. 즉 **스웜 그림의 존재 이유인 "겹치지 않는 배치"가 무너진 것**이며, 겹친 만큼 밀도를 과소하게 보이게 한다. 경고가 나오면 스트립이나 바이올린으로 바꾸라는 신호로 받아들여야 한다. (연습문제 4에서 확인한다.)

---

## 3. 왜 점을 겹쳐 그리는가

상자그림만 그렸을 때 놓치는 것이 셋 있다.

**첫째, 표본 크기.** 상자그림은 $n = 5$든 $n = 5000$이든 똑같이 생겼다. 상자의 크기가 표본 크기를 반영하지 않는다. 점을 찍으면 개수가 그대로 보인다.

**둘째, 다봉성.** 봉우리가 둘인 분포도 상자그림에서는 평범한 상자로 보인다. (앞 쪽의 [바이올린 그림](violin.md)이 이 문제를 다루었다.)

**셋째, 군집과 이산성.** 값이 특정 지점에 반복해서 몰려 있거나(측정 한계, 반올림), 실은 이산값인데 연속형처럼 보이는 경우가 있다. 점을 찍으면 가로줄로 늘어선 점들이 이를 드러낸다.

!!! warning "막대그림 + 오차막대는 최악의 선택인 경우가 많다"
    집단별 평균을 막대로, 표준오차를 오차막대로 그린 그림(이른바 **다이너마이트 플롯**)을 생물·의학 논문에서 흔히 본다. 이 그림은 위 세 가지를 **전부** 감춘다. 표본 크기도, 분포 모양도, 이상치도 보이지 않는다.

    같은 막대+오차막대 그림 뒤에 정규분포 자료가 있을 수도, 이상치 하나가 평균을 끌어올린 자료가 있을 수도, 봉우리가 둘인 자료가 있을 수도 있다.

    $n$이 작을 때(대략 30 이하)는 **점을 찍는 것이 거의 언제나 낫다.** 최근 여러 학술지(PLOS Biology, eLife, Nature 계열 등)가 편집 방침으로 이를 권장하거나 요구한다.


<div class="aibox" markdown>

**AI로 보는 통계학 1.** 다섯 번 돌린 점을 다 찍어라

위 쪽지가 「$n$ 이 작을 때는 점을 찍는 것이 거의 언제나 낫다」고 했다. **모형을
견주는 자리가 바로 그 작은 $n$ 이다.** 같은 코드를 난수 시드만 바꿔 다시 돌리면
점수가 달라지므로, 한 방법의 성적은 점 하나가 아니라 **점 몇 개의 그룹**이다. 그런데
그 그룹이 보통 셋에서 다섯이다.

얼마나 작은 $n$ 인지 수로 보자. 참 성적이 $80.0\%$ 인 방법 ㄱ 과 $80.5\%$ 인 방법 ㄴ 이
있고, 시드에 따른 변동이 표준편차 $1.0$ 퍼센트포인트라고 하자. **참 차이는 변동의
절반밖에 안 된다.**

![다섯 번 돌린 점수를 점으로 찍은 그림과, 돌리는 횟수에 따른 뒤집힘 확률과 최고 점수의 거품](./img/seed_dots.png)

| 방법마다 돌리는 횟수 | 평균으로 견주어 **진 쪽**을 고를 확률 | 최고 점수가 참 평균보다 높은 정도 |
|---:|---:|---:|
| $3$ | $27.0\%$ | $+0.85$ %p |
| $5$ | $21.5\%$ | $+1.16$ %p |
| $10$ | $13.2\%$ | $+1.53$ %p |
| $20$ | $5.7\%$ | $+1.86$ %p |

두 열이 **반대 방향**으로 움직이는 것이 요점이다. 많이 돌릴수록 평균으로 견주는 일은
정확해지지만(왼쪽), **가장 좋은 한 번을 골라 적는 일은 더 부풀려진다**(오른쪽). $5$ 번
돌려 최고 점수를 적으면 $+1.16$ 퍼센트포인트가 붙는데, 이것은 **참 차이 $0.50$ 의
두 배가 넘는다.** 두 방법을 그렇게 견주면 이긴 쪽은 더 운이 좋았던 쪽이다.

그림 ① 이 그 한 판이다. 점 다섯씩을 찍어 놓으면 두 그룹이 **겹친다**는 것이 바로
보이고, 평균을 가로선으로 그어도 그 선이 변동 안에 있다는 것이 함께 보인다. 같은
자료를 막대 둘과 오차막대로 그리면 그 중첩이 사라진다 — 위 쪽지가 말한 그대로다.

**점을 다 찍어서 할 수 있는 일은 「이 차이를 믿을 수 있는가」를 묻게 만드는 것까지다.** 답을 하려면 몇 번을 돌렸는지, 무엇을 고정하고 무엇을 흔들었는지를 적어야
하고, 그것은 그림이 아니라 글이 할 일이다.

</div>

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff med" title="중간"></span>
위 출력에서 B와 C의 평균은 7.01과 6.63으로 비슷하다. 그런데 그림에서 두 집단은 뚜렷하게 달라 보인다. 무엇이 다르며, 상자그림만 보고도 그 차이를 알 수 있었겠는가?

</div>

??? success "풀이"
    **다른 것은 산포다.** 표준편차가 B는 1.47, C는 0.82로 B가 거의 두 배 크다. 스트립 그림에서 B의 점들은 3.7에서 9.5까지 넓게 흩어져 있고, C는 4.9에서 8.0 사이에 모여 있다.

    **상자그림만으로도 부분적으로는 알 수 있었다.** 상자(사분위범위)의 높이가 B에서 더 크고, 수염도 더 길다. 아래쪽 이상치 하나도 표시된다.

    **다만 놓치는 것이 있다.** 상자그림에서 B의 아래쪽 점 3.7은 "이상치" 하나로 표시되고, 그것이 나머지 17개와 얼마나 떨어져 있는지, 그 사이가 비어 있는지 차 있는지는 알 수 없다. 스트립 그림을 보면 3.7과 그다음 값(4.7) 사이가 비어 있어 정말로 동떨어진 값임이 확인된다.

    **또한 상자그림은 두 집단이 각각 18개라는 사실을 전혀 알려 주지 않는다.** $n = 18$이라면 [SD](../../glossary.md#sd)의 차이(1.47 대 0.82)가 우연일 가능성도 진지하게 고려해야 한다. 표본 크기를 모르면 그 판단 자체를 할 수 없다.

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
어떤 연구자가 각 집단 $n = 400$인 자료에 `swarmplot`을 그렸더니 경고가 났고, 스웜의 가로 폭이 양쪽 끝에서 납작하게 잘려 사각형처럼 보였다. 어떻게 해야 하는가?

</div>

??? success "풀이"
    **경고를 무시하면 안 된다.** 다만 깨지는 것이 무엇인지는 정확히 보아야 한다. 점은 하나도 사라지지 않고 범주 폭을 넘어가지도 않는다 — 보기 1 에서 재어 본 대로 반폭이 $0.4000$ 에서 딱 멈추고, 자리를 못 찾은 점은 그 울타리에 그대로 쌓인다. 깨지는 것은 **폭이 밀도에 비례한다는 약속**이다. 양쪽 끝이 납작하게 잘린 구간의 폭이 고른 것은 밀도가 고르기 때문이 아니라 더 넓어질 자리가 없어서이고, 그림은 그래도 여전히 "폭"을 보여 준다. 그림이 자료를 **그대로** 보여 주지 않게 되는 것이 여기서다.

    **대안을 상황에 따라 고른다.**

    1. **바이올린 그림 + 상자그림.** $n = 400$이면 밀도추정이 안정적이므로 바이올린이 분포 모양을 제대로 보여 준다. 안쪽에 작은 상자그림을 넣으면 요약도 함께 전달된다. **이것이 기본 선택이다.**

    2. **스트립 그림 + 낮은 투명도.** `stripplot(jitter=0.3, alpha=0.2, size=3)`처럼 하면 400개도 그릴 수 있다. 점이 겹치는 곳이 진해져 밀도가 드러난다. 원자료를 반드시 보여야 하는 자리라면 이쪽이다.

    3. **둘을 겹친다.** 바이올린을 옅게 깔고 그 위에 투명한 스트립 점을 얹는 것이 요즘 널리 쓰이는 방식이다.

    **하지 말아야 할 것: 점 크기만 줄여서 스웜을 유지하기.** 점을 작게 하면 경고는 사라질 수 있지만, 보기 1 에서 본 대로 표식 크기가 곧 히스토그램의 구간 폭이므로 스웜의 모양이 더 들쭉날쭉해지고, 점 하나하나가 보이지 않아 원자료를 보여 준다는 이점도 사라진다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
어떤 논문이 처리군과 대조군의 평균을 막대로, ±1 표준오차를 오차막대로 그렸다. 각 군 $n = 8$이고 막대는 거의 같은 높이인데 저자는 "차이가 없다"고 결론지었다. 이 그림과 결론을 비판하라.

</div>

??? success "풀이"
    **그림의 문제.**

    1. **$n = 8$인데 점을 찍지 않았다.** 여덟 개는 다 그려도 전혀 붐비지 않는다. 점을 찍지 않을 이유가 없다.
    2. **분포 모양이 완전히 감춰졌다.** 두 군 각각이 뭉쳐 있는지 갈라져 있는지, 이상치가 있는지 알 수 없다. $n = 8$에서 이상치 하나는 평균을 크게 흔든다.
    3. **막대 자체가 불필요하다.** 평균은 점 하나면 되고, 막대는 0부터 평균까지의 넓이가 아무 의미도 없는데 시각적 무게만 차지한다.
    4. **오차막대가 무엇인지 밝혔는지 확인해야 한다.** SD인지 [SE](../../glossary.md#se)인지 [CI](../../glossary.md#ci)인지에 따라 길이가 크게 달라진다(8.1절 [오차막대 그림](../../ch08/foundations/error_bars.md)에서 다룬다).

    **결론의 문제.**

    "차이가 없다"는 **"차이를 검출하지 못했다"와 다르다.** $n = 8$이면 검정력이 매우 낮아, 실제로 상당한 차이가 있어도 통계적으로 잡아내지 못하는 것이 정상이다. 귀무가설(null hypothesis)을 기각하지 못한 것을 귀무가설의 증거로 삼는 것은 흔한 오류다.

    **어떻게 해야 하는가.**

    - 여덟 개 점을 모두 찍고(스웜 그림), 그 위에 평균과 신뢰구간을 표시한다.
    - "차이가 없다" 대신 **차이의 추정치와 신뢰구간**을 보고한다. 예컨대 "차이 = 0.3, 95% CI = [−2.1, 2.7]"이라면 이 자료로는 큰 차이도 배제할 수 없다는 사실이 드러난다.
    - 두 군이 동등하다고 주장하려면 **동등성 검정**(equivalence test)을 설계 단계에서 계획해야 한다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
연습문제 2의 경고가 정확히 무엇을 뜻하는지 확인하라. 점이 **사라지는가**, 아니면 다른 일이 벌어지는가?

</div>

??? success "풀이"
    ```python
    import warnings
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    rng = np.random.default_rng(0)

    print(f"{'n':>6}{'그림 크기':>12}{'그려진 점':>11}{'경고 메시지':>14}")
    for n, size in [(600, (2, 3)), (2000, (2, 3)), (2000, (6, 4))]:
        d = rng.normal(0, 1, n)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, ax = plt.subplots(figsize=size)
            sns.swarmplot(y=d, ax=ax, size=5)
            fig.canvas.draw()                       # 배치는 그릴 때 결정된다
            drawn = len(ax.collections[0].get_offsets())
            plt.close(fig)
        msg = str(caught[0].message).split(";")[0] if caught else "없음"
        print(f"{n:>6}{str(size):>12}{drawn:>11}   {msg}")
    ```

    출력:

    ```
         n       그림 크기      그려진 점        경고 메시지
       600      (2, 3)        600   51.2% of the points cannot be placed
      2000      (2, 3)       2000   78.1% of the points cannot be placed
      2000      (6, 4)       2000   34.8% of the points cannot be placed
    ```

    **점은 하나도 사라지지 않는다.** $n = 2000$이면 $2000$개가 모두 그려진다. 경고는 "$78.1\%$의 점을 (겹치지 않게) **배치할 수 없다**"는 뜻이지 "그리지 않는다"가 아니다.

    **그렇다면 무엇이 문제인가.** 스웜 그림의 존재 이유는 **겹치지 않는 배치**다. 그 배치가 불가능해지면 점들이 서로 겹쳐 놓이고, 겹친 만큼 **밀도가 과소하게 보인다.** 결과적으로 스트립 그림보다 나을 것이 없으면서 계산만 오래 걸린다.

    **경고는 그림 크기와 마커 크기에 의존한다.** 위 표에서 같은 $n = 2000$인데 그림을 크게 하면 배치 불가 비율이 $78.1\%$에서 $34.8\%$로 줄어든다. 즉 **경고는 자료의 성질이 아니라 렌더링 조건에 대한 것**이다.

    **함의가 중요하다.** 같은 코드로 만든 그림이 논문 크기로 줄이면 겹치고, 발표 자료 크기로 키우면 안 겹칠 수 있다. **최종 출력 크기에서 확인해야 한다.**

    **대응.**

    | 방법 | 효과 |
    |---|---|
    | `size=` 를 줄인다 | 더 많은 점을 배치할 수 있다 |
    | 그림을 키운다 | 같은 효과, 다만 지면 제약이 있다 |
    | `stripplot` 으로 바꾼다 | 중첩을 무작위로 푼다 |
    | 바이올린·상자그림으로 간다 | $n$이 수백 이상이면 이쪽이 정답 |

    **경고를 끄지 마라.** 경고가 나온 채로 그린 스웜 그림은 밀도를 왜곡하며, 독자는 그 사실을 알 수 없다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
본문 $2$절이 스트립은 무작위, 스웜은 결정적이라고 했다. 이를 직접 확인하고 **재현성** 관점에서 무엇을 뜻하는지 논하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    rng = np.random.default_rng(0)
    d = rng.normal(0, 1, 50)

    def x_positions(kind, **kw):
        fig, ax = plt.subplots()
        (sns.stripplot if kind == "strip" else sns.swarmplot)(y=d, ax=ax, **kw)
        pos = ax.collections[0].get_offsets()[:, 0].copy()
        plt.close(fig)
        return pos

    s1, s2, s3 = x_positions("strip"), x_positions("strip"), x_positions("strip")
    w1, w2 = x_positions("swarm"), x_positions("swarm")
    print(f"stripplot 세 번: 1=2? {np.allclose(s1, s2)}   2=3? {np.allclose(s2, s3)}")
    print(f"swarmplot 두 번: 1=2? {np.allclose(w1, w2)}")

    np.random.seed(42); a = x_positions("strip")
    np.random.seed(42); b = x_positions("strip")
    print(f"\nnp.random.seed 를 고정하면 stripplot 도 같은가: {np.allclose(a, b)}")
    ```

    출력:

    ```
    stripplot 세 번: 1=2? False   2=3? False
    swarmplot 두 번: 1=2? True

    np.random.seed 를 고정하면 stripplot 도 같은가: True
    ```

    **스트립은 매번 다르고 스웜은 항상 같다.** 본문의 설명이 확인된다.

    **재현성 관점에서 무엇을 뜻하는가.**

    - **논문 그림을 다시 만들면 점의 가로 위치가 달라진다.** 자료가 같아도 그림이 달라지므로, 심사자가 재현했을 때 "다른 그림"으로 보일 수 있다.
    - **시드를 고정하면 해결된다.** 위에서 `np.random.seed` 로 고정하니 같은 배치가 나온다. seaborn의 지터는 전역 난수 상태를 쓰므로, **분석 스크립트 맨 앞에서 시드를 고정하는 습관**이 그림에도 적용된다.
    - **스웜은 이 걱정이 없다.** 결정적 알고리즘이므로 언제나 같다. 다만 연습문제 4에서 보았듯 **그림 크기에 의존**하므로 완전히 자유롭지는 않다.

    **더 깊은 문제.** 지터는 **자료에 없는 가로 변동을 더하는 것**이다. 2.5절 [산점도](scatter.md) 연습문제 4에서 본 대로, 지터 폭이 지나치면 정보가 손상된다. 스트립 그림의 가로축은 **아무 의미가 없다**는 점을 독자가 알아야 하며, 축 레이블을 비워 두거나 범주 이름만 두는 것이 그 신호가 된다.

    **스웜의 가로 폭은 반대로 의미가 있다.** 본문이 말한 대로 그 값 근처의 밀도에 비례한다. **같은 점 그림인데 가로축의 의미가 정반대**이므로, 그림 설명에서 어느 쪽인지 밝히는 것이 좋다.

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
연습문제 3의 상황을 수치로 재현하라. $n = 8$인 두 군의 막대 + 오차막대가 무엇을 감추는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import stats

    # 그림에 한글이 들어가므로 한글 글꼴을 지정한다(지정하지 않으면 네모로 깨진다).
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams['axes.unicode_minus'] = False

    rng = np.random.default_rng(11)
    control = np.array([4.9, 5.1, 5.0, 4.8, 5.2, 5.0, 4.9, 5.1])
    treated = np.array([5.0, 5.1, 4.9, 5.2, 5.0, 4.8, 9.8, 5.1])   # 한 개체만 크게 반응

    for name, d in [("대조", control), ("처리", treated)]:
        print(f"{name}: 평균 {d.mean():.3f}  SE {d.std(ddof=1)/np.sqrt(len(d)):.3f}  "
              f"중앙값 {np.median(d):.3f}  범위 {d.min():.1f}~{d.max():.1f}")
    print(f"\nt 검정 p = {stats.ttest_ind(treated, control)[1]:.4f}")
    print(f"윌콕슨 순위합 p = {stats.mannwhitneyu(treated, control)[1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    means = [control.mean(), treated.mean()]
    ses = [control.std(ddof=1)/np.sqrt(8), treated.std(ddof=1)/np.sqrt(8)]
    axes[0].bar(["대조", "처리"], means, yerr=ses, capsize=6)
    axes[0].set_title("막대 + ±1 SE\n— 겹치므로 '차이 없음'?", fontsize=9)
    for i, d in enumerate([control, treated]):
        axes[1].scatter(np.full(len(d), i) + rng.normal(0, 0.05, len(d)), d, s=40, alpha=0.8)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["대조", "처리"])
    axes[1].set_title("점을 찍으면\n— 한 개체만 반응했다", fontsize=9)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
    대조: 평균 5.000  SE 0.046  중앙값 5.000  범위 4.8~5.2
    처리: 평균 5.613  SE 0.600  중앙값 5.050  범위 4.8~9.8

    t 검정 p = 0.3259
    윌콕슨 순위합 p = 0.5559
    ```

    ![n=8 에서 막대와 점의 차이](./img/strip_swarm_275.png)

    **막대 그림에서는 두 막대의 높이 차이가 작아 보이고 오차막대가 (가까스로) 겹친다.** 대조군은 $5.000 \pm 0.046$이라 $[4.954,\ 5.046]$, 처리군은 $5.613 \pm 0.600$이라 $[5.013,\ 6.213]$으로, 두 구간이 $5.013$–$5.046$ 사이에서 살짝 포개진다. 저자의 "차이가 없다"는 결론이 그럴듯해 보인다.

    **점을 찍으면 전혀 다른 이야기가 나온다.** 처리군의 일곱 개체는 대조군과 구별되지 않고, **단 한 개체만 $9.8$로 크게 반응했다.** 이는 "효과가 없다"도 "효과가 있다"도 아니고 **"일부 개체만 반응한다"** 는 제3의 가능성이다.

    **그림이 감춘 것 세 가지.**

    - **표본 크기.** $n = 8$이라는 사실이 막대 그림 어디에도 없다.
    - **분포의 모양.** 처리군은 사실상 두 덩어리다.
    - **평균이 대푯값이 아니라는 사실.** 처리군 평균 $5.61$인 개체는 한 명도 없다.

    **검정 결과도 다르다.** p 값이 $t$ 검정은 $0.3259$, 순위 기반 검정은 $0.5559$ 로 꽤 다르지만 둘 다 차이를 검출하지 못한다. $t$ 검정은 이상치 하나에 끌려가고, 순위 기반 검정은 그 개체가 얼마나 크게 반응했는지를 순위 하나로만 센다. 어느 쪽도 "일부만 반응한다"는 구조를 직접 말해 주지 못한다.

    **올바른 보고.** $n = 8$이면 **점을 모두 찍는 것이 정보 손실이 전혀 없는 유일한 선택**이다. 본문 $3$절의 경고 상자가 말한 그대로이며, 여러 학술지가 이를 요구하게 된 이유이기도 하다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
점 그림을 **상자그림이나 바이올린과 겹쳐** 그리는 것이 표준 관행이 되었다. 겹쳐 그릴 때의 실무적 주의점을 정리하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 그림에 한글이 들어가므로 한글 글꼴을 지정한다(지정하지 않으면 네모로 깨진다).
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams['axes.unicode_minus'] = False

    rng = np.random.default_rng(5)
    groups = ["A", "B", "C"]
    data = [rng.normal(5, 1, 25), rng.gamma(2, 1.2, 25), 
            np.concatenate([rng.normal(3, 0.5, 12), rng.normal(7, 0.5, 13)])]
    flat = np.concatenate(data)
    label = np.repeat(groups, 25)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    sns.boxplot(x=label, y=flat, ax=axes[0])
    sns.stripplot(x=label, y=flat, ax=axes[0], color="black", size=3, alpha=0.6)
    axes[0].set_title("상자 + 점 (점이 상자에 묻힌다)", fontsize=9)

    sns.boxplot(x=label, y=flat, ax=axes[1], showfliers=False,
                boxprops=dict(facecolor="none"), width=0.5)
    sns.stripplot(x=label, y=flat, ax=axes[1], color="C0", size=4, alpha=0.7)
    axes[1].set_title("상자 속을 비우고 이상치 중복 제거", fontsize=9)

    sns.violinplot(x=label, y=flat, ax=axes[2], inner=None, cut=0, color="lightgray")
    sns.swarmplot(x=label, y=flat, ax=axes[2], size=3.5, color="C0")
    axes[2].set_title("바이올린 + 스웜", fontsize=9)
    fig.tight_layout()
    plt.show()

    for g, d in zip(groups, data):
        q1, q3 = np.percentile(d, [25, 75])
        n_out = np.sum((d < q1 - 1.5 * (q3 - q1)) | (d > q3 + 1.5 * (q3 - q1)))
        print(f"  {g}: n={len(d)}  중앙값 {np.median(d):.2f}  이상치로 표시될 점 {n_out}개")
    ```

    출력:

    ```
      A: n=25  중앙값 4.75  이상치로 표시될 점 0개
      B: n=25  중앙값 1.63  이상치로 표시될 점 0개
      C: n=25  중앙값 6.08  이상치로 표시될 점 0개
    ```

    ![점을 상자·바이올린과 겹쳐 그리는 세 방식](./img/strip_swarm_333.png)

    **겹쳐 그릴 때의 주의점 다섯 가지.**

    **첫째, 이상치가 두 번 그려진다.** 상자그림은 울타리 밖 점을 따로 찍는데, 그 위에 원자료 점을 또 찍으면 같은 관측이 두 개로 보인다. **`showfliers=False` 로 상자그림의 이상치 표시를 꺼야 한다.** 위 출력에서는 세 집단 모두 울타리 밖 점이 $0$ 개라 이 자료에서는 중복이 생기지 않았지만, 하나라도 있으면 그대로 두 번 찍힌다.

    **둘째, 상자가 점을 가린다.** 상자를 채우면 안쪽 점이 묻힌다. `boxprops=dict(facecolor="none")` 로 속을 비우거나, 점을 상자 위(`zorder`)에 그린다.

    **셋째, 색이 충돌한다.** 상자와 점이 같은 색이면 구별되지 않는다. 상자는 옅은 회색, 점은 진한 색으로 하는 것이 무난하다.

    **넷째, 바이올린과 겹칠 때는 `inner=None`.** 바이올린 기본값은 안쪽에 작은 상자그림을 그리는데, 점과 겹치면 지저분해진다. 그리고 `cut=0` 으로 자료 범위 밖으로 뻗지 않게 한다(2.5절 [바이올린 그림](violin.md) 연습문제 9).

    **다섯째, $n$이 크면 겹쳐 그리는 의미가 없다.** 점이 수백 개면 검은 덩어리가 되어 정보도 없이 그림만 어지럽힌다. 그 경우 바이올린만, 또는 점을 아주 작고 투명하게.

    **왜 그럼에도 겹쳐 그리는가.** 요약(상자·바이올린)과 원자료(점)가 **서로 다른 것을 보여 주기 때문**이다. 요약은 비교를 쉽게 하고, 점은 그 요약이 믿을 만한지 보여 준다. 이 장 전체에서 반복된 주제다.

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
본문 $3$절의 셋째 항목 **"군집과 이산성"** 을 확인하라. 점 그림이 어떻게 그것을 드러내는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 그림에 한글이 들어가므로 한글 글꼴을 지정한다(지정하지 않으면 네모로 깨진다).
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams['axes.unicode_minus'] = False

    rng = np.random.default_rng(9)
    n = 120
    true = rng.normal(50, 12, n)
    rounded = np.round(true / 5) * 5                       # 5 단위로 반올림
    censored = np.clip(true, 30, 70)                       # 측정 한계에서 경계로 쌓임(중도절단)

    for name, d in [("원자료", true), ("5 단위 반올림", rounded), ("30~70 에서 중도절단", censored)]:
        u = len(np.unique(np.round(d, 6)))
        print(f"{name:>14}: 서로 다른 값 {u:>3}개 / {n}개   "
              f"중앙값 {np.median(d):.2f}   IQR {np.subtract(*np.percentile(d, [75, 25])):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    label = np.repeat(["원자료", "반올림", "중도절단"], n)
    flat = np.concatenate([true, rounded, censored])
    sns.boxplot(x=label, y=flat, ax=axes[0])
    axes[0].set_title("상자그림 — 셋이 비슷해 보인다", fontsize=10)
    sns.stripplot(x=label, y=flat, ax=axes[1], size=3, alpha=0.6)
    axes[1].set_title("점 그림 — 가로줄과 군집이 보인다", fontsize=10)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
               원자료: 서로 다른 값 120개 / 120개   중앙값 49.99   IQR 16.82
          5 단위 반올림: 서로 다른 값  13개 / 120개   중앙값 50.00   IQR 20.00
     30~70 에서 중도절단: 서로 다른 값 109개 / 120개   중앙값 49.99   IQR 16.82
    ```

    ![반올림과 중도절단이 점 그림에 드러나는 모습](./img/strip_swarm_395.png)

    **상자그림에서는 세 자료가 비슷해 보인다.** 중앙값과 [IQR](../../glossary.md#iqr)이 크게 다르지 않기 때문이다.

    **점 그림에서는 즉시 드러난다.**

    - **반올림 자료**는 점들이 **가로줄로 늘어선다.** $5$의 배수에만 점이 있으므로 이산적인 층이 보인다(2.2절 [히스토그램과 밀도 그림](../exploration/histograms.md) 연습문제 9의 자릿수 쏠림).
    - **중도절단(censoring) 자료**는 $30$과 $70$에 점이 **빽빽하게 쌓인다.** 측정 한계 밖의 값이 모두 그 지점으로 모였기 때문이다.

    **왜 이것이 중요한가.**

    - **반올림은 분산을 부풀리고**(밀도가 매끄러우면 반올림 폭 $h$ 에 대해 대략 $h^2/12$ 만큼이다. 셰퍼드 보정이며 5.6절 [분산의 표집분포](../../ch05/applications/sample_variance.md) 연습문제 8 에서 다룬다. 여기서는 $h = 5$ 라 $25/12 \approx 2.08$ 로, 모분산 $\sigma^2 = 12^2 = 144$ 에 비하면 작다) 특정 분위수를 반올림된 값에 고정시킨다.
    - **중도절단은 양 끝의 값을 경계로 끌어당겨 분포를 왜곡한다.** 중도절단된 자료로 계산한 표준편차는 참값보다 작다.
    - **둘 다 요약통계량만으로는 알 수 없다.** 원자료를 보아야 한다.

    **점 그림의 고유한 가치가 여기 있다.** 상자그림·바이올린·히스토그램은 모두 자료를 **요약하거나 평활**하므로 이산성을 지운다. 점 그림만이 관측값을 있는 그대로 보여 준다.

    **실무 습관.** 새 자료를 받으면 **먼저 점을 찍어 보라.** 예상치 못한 층, 벽, 군집이 보이면 자료 수집 과정에 무슨 일이 있었는지 물어야 한다. 2.1절 [자료의 종류](../data_types/data_types.md) 연습문제 9의 "자료를 처음 받았을 때의 점검표"와 같은 정신이다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
집단마다 **표본 크기가 크게 다를 때** 점 그림에 어떤 문제가 생기며 어떻게 다루는가?

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 그림에 한글이 들어가므로 한글 글꼴을 지정한다(지정하지 않으면 네모로 깨진다).
    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams['axes.unicode_minus'] = False

    rng = np.random.default_rng(7)
    sizes = [8, 40, 300]
    data = [rng.normal(5, 1.5, n) for n in sizes]
    label = np.concatenate([[f"n={n}"] * n for n in sizes])
    flat = np.concatenate(data)

    for n, d in zip(sizes, data):
        se = d.std(ddof=1) / np.sqrt(n)
        print(f"  n={n:>3}: 평균 {d.mean():.3f}  SE {se:.3f}  "
              f"95% CI 반폭 {1.96 * se:.3f}  범위 {d.min():.2f}~{d.max():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    sns.stripplot(x=label, y=flat, ax=axes[0], size=4, alpha=0.5)
    axes[0].set_title("점 그림 — 밀도가 n 에 좌우된다", fontsize=10)
    sns.violinplot(x=label, y=flat, ax=axes[1], inner="quartile", cut=0,
                   density_norm="width")
    axes[1].set_title("바이올린 (폭 정규화)", fontsize=10)
    fig.tight_layout()
    plt.show()
    ```

    출력:

    ```
      n=  8: 평균 4.829  SE 0.393  95% CI 반폭 0.770  범위 3.51~7.01
      n= 40: 평균 4.434  SE 0.206  95% CI 반폭 0.404  범위 1.22~7.04
      n=300: 평균 4.899  SE 0.081  95% CI 반폭 0.158  범위 0.12~8.37
    ```

    ![표본 크기가 다른 집단의 점 그림](./img/strip_swarm_453.png)

    **문제는 시각적 무게가 $n$에 비례한다는 것이다.** $n = 300$인 집단은 점이 빽빽해 진하게 보이고, $n = 8$인 집단은 성기게 보인다. 독자는 진한 쪽을 "더 확실한" 또는 "더 중요한" 것으로 받아들이기 쉽다.

    **그런데 그 인상은 절반만 옳다.** $n$이 크면 평균 추정이 정밀한 것은 맞다($SE$가 작다). 그러나 **점의 밀도는 개별 관측의 산포이지 추정의 정밀도가 아니다.** 두 가지가 시각적으로 섞인다.

    **대응.**

    | 방법 | 효과 |
    |---|---|
    | **$n$을 축 레이블에 적는다** | 가장 단순하고 확실하다 |
    | **투명도를 $n$에 맞춰 조절** | 큰 집단의 점을 더 투명하게 |
    | **바이올린 폭 정규화**(`density_norm="width"`) | 모든 집단의 최대 폭을 같게 |
    | **바이올린 폭을 $n$에 비례**(`density_norm="count"`) | 반대로 $n$을 폭으로 부호화 |
    | **평균과 신뢰구간을 겹쳐 그린다** | 추정의 정밀도를 따로 표시 |

    **셋째와 넷째가 정반대라는 점이 중요하다.** 2.5절 [바이올린 그림](violin.md) 연습문제 5에서 다룬 선택이며, **무엇을 비교하려는지**가 답을 정한다. 분포의 **모양**을 비교하려면 폭을 정규화하고, 집단의 **크기**도 함께 보이려면 비례시킨다.

    **가장 흔한 실수는 아무 선택도 하지 않는 것이다.** 기본값이 무엇인지 모른 채 그리면, 독자가 폭을 어떻게 읽어야 할지 알 수 없다. **그림 설명에 밝혀야 한다.**

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff med" title="중간"></span>
이 절과 앞 절들을 종합해, **집단별 분포를 비교하는 그림**의 결정 규칙을 만들어라.

</div>

??? success "풀이"
    **표본 크기가 첫 번째 갈림길이다.**

    | 집단당 $n$ | 권장 | 이유 |
    |---|---|---|
    | $\lesssim 10$ | **점만** (스웜) | 요약이 무의미하다 |
    | $10$–$30$ | **점 + 상자** | 점이 주, 상자가 보조 |
    | $30$–$100$ | **상자 + 점**, 또는 바이올린 + 점 | 둘 다 읽을 만하다 |
    | $100$–$1000$ | **바이올린** 또는 상자 | 점은 덩어리가 된다 |
    | $\gtrsim 1000$ | 바이올린, 능선 그림, ECDF | 요약이 유일한 선택 |

    **그 다음 질문들.**

    | 질문 | 답이 "예"라면 |
    |---|---|
    | 자료가 이산이거나 값의 종류가 적은가 | 점 그림 또는 막대 (바이올린 금지) |
    | 봉우리가 여럿일 가능성이 있는가 | 바이올린 또는 점 (상자그림만은 금지) |
    | 집단 크기가 크게 다른가 | $n$ 표기 + 폭 정규화 선택 |
    | 짝지은 자료인가 | 개인별 연결선 (8.1절 [오차막대 그림](../../ch08/foundations/error_bars.md) 연습문제 4) |
    | 집단이 아주 많은가 ($\gtrsim 10$) | 능선 그림, 또는 요약 통계량의 점그림 |
    | 이상치가 관심사인가 | 점을 반드시 포함 |
    | 평균 비교가 목적인가 | **차이의 신뢰구간**을 따로 그린다 |

    **마지막 줄이 이 장 전체의 결론에 가깝다.** 분포를 보여 주는 그림과 **비교를 판정하는 그림**은 다르다. 앞의 것은 자료가 어떻게 생겼는지 보여 주고, 뒤의 것은 차이가 잡음보다 큰지 보여 준다. 하나의 그림에 두 가지를 모두 담으려다 어느 쪽도 못 하는 경우가 많다.

    **그리고 어떤 경우에도 하지 말아야 할 것.**

    - **$n$이 작은데 막대 + 오차막대만 그리기** (연습문제 3, 6)
    - **$n$을 표시하지 않기**
    - **오차막대의 정의를 밝히지 않기** (8.1절 [오차막대 그림](../../ch08/foundations/error_bars.md) 연습문제 3)
    - **이산 자료에 바이올린 쓰기** (2.5절 [바이올린 그림](violin.md) 연습문제 10)
    - **경고를 무시하고 스웜 그리기** (연습문제 4)

    **원칙 하나로 줄이면.** **자료가 허락하는 한 자료를 보여 주어라.** 요약은 자료를 볼 수 없을 때의 차선책이다.

---

## 정리하며

스트립 그림과 스웜 그림은 **요약이 감추는 것을 되돌려 놓는다.**

- **스트립**: 무작위 지터로 중첩을 푼다. 점이 많아도 쓸 수 있다.
- **스웜**: 결정적으로 밀어 겹치지 않게 한다. 가로 폭이 밀도를 나타내지만 $n$이 크면 무너진다.
- **상자그림이나 바이올린 그림과 겹쳐** 요약과 원자료를 한 그림에 담는 것이 표준적인 쓰임이다.

$n$이 작을 때 점을 찍지 않을 이유는 거의 없다. 표본 크기, 분포 모양, 이상치가 모두 공짜로 딸려 온다.

다음 쪽부터는 변수가 **둘**인 수치형 자료로 넘어간다. 첫 도구는 **[산점도](scatter.md)**다.
