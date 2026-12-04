# 상관 타원 그림

## 개요

<div class="leadbox" markdown>

**들어가는 이야기** — 몰아 담으면 나눠 담은 뜻이 없다

같이 오르고 같이 내리는 것끼리 몰아 담으면 나눠 담은 뜻이 없다. 그래서 돈을 어디에 나눌지 정하기 전에 업종끼리 얼마나 함께 움직이는지를 본다. 이 쪽 보기 2 의 다섯 업종에서 기술과 금융은 상관이 $0.97$ 로 거의 한 몸이고, 기술과 공공서비스는 $-0.65$ 로 서로 반대로 움직이며, 원자재는 나머지 넷과의 상관이 모두 $0$ 에 가깝다. 변수가 다섯이면 볼 쌍이 열이고($5 \times 4 / 2$) 변수가 늘면 그 수는 제곱으로 불어난다. 그 수를 하나씩 읽는 대신 **격자 한 장에 실어 모양으로** 훑는 것이 상관 타원 그림이다. 칸마다 타원 하나를 놓고 납작한 정도에 상관의 크기를, 기울기에 부호를 싣는다.

거기서 쓸모 둘이 따라 나온다. 회색조로 인쇄하거나 색각 이상이 있는 독자를 생각하면 상관을 색이 아니라 **모양**에 실어야 하고, 타원이 그 답이다 — 이심률이 $\lvert r \rvert$ 을 나르고 기울기가 부호를 나른다. 색을 한 칸도 쓰지 않아도 읽힌다. 색으로 부호화하면 인쇄와 색각 두 가지를 다 걱정해야 하는데 모양은 그 둘에서 자유롭다.

그런데 모양이 눈에 들어오려면 꽤 큰 상관이 필요하다. $\lvert r \rvert = 0.3$ 에서 이 쪽의 부호화가 내놓는 축비는 $1.464$ 로, 단축이 장축의 $68\%$ 나 되어 원과 구별되지 않는다. 약한 상관들이 모두 동그라미로 보인다는 뜻이다. 같은 상관을 등밀도 타원의 축비로 재면 $\sqrt{(1+\lvert r\rvert)/(1-\lvert r\rvert)}$ 이고, 이 쪽의 부호화는 그것을 셈이 쉬운 쪽으로 단순화한 것이다 — 작은 상관에서는 두 모양이 가깝고 큰 상관에서는 갈린다.

<figure markdown>
![세 칸짜리 그림. 왼쪽은 두 가지 부호화가 상관의 크기에 따라 내놓는 타원의 축비 곡선으로, 축비 1.5 에 못 미쳐 원과 구별되지 않는 영역이 상관 0.32 와 0.38 까지 올라온다. 오른쪽 위아래는 같은 수를 타원으로 직접 그린 띠로, 상관 0 과 0.15 와 0.3 의 세 칸이 두 줄 모두 동그라미로 보인다](./img/ellipse_hides_small_r.png){ width="980" }
  <figcaption markdown>**왼쪽.** 이 쪽의 부호화는 축비가 $1.01/(0.99-\lvert r\rvert)$ 이고 등밀도 타원은 $\sqrt{(1+\lvert r\rvert)/(1-\lvert r\rvert)}$ 다. 두 곡선은 $\lvert r\rvert = 0.8$ 에서 $5.32$ 대 $3.00$ 으로 크게 갈리지만 **작은 $\lvert r\rvert$ 에서는 둘 다 $1$ 에 붙어 있다.** 축비 $1.5$ 에 못 미치는 영역이 이 쪽의 부호화에서 $\lvert r\rvert = 0.32$, 등밀도 타원에서 $0.38$ 까지 올라온다. **오른쪽.** 같은 수를 타원으로 직접 그렸다. 앞의 세 칸이 두 줄 모두 동그라미다 — **실제 분석에서 흥미로운 상관이 흔히 바로 그 구간에 있다.** 그래서 타원만으로는 모자라고, 이 쪽의 코드가 색을 함께 쓰는 까닭이 그것이다.</figcaption>
</figure>

그러면 왜 하필 타원이고, 색을 버린 대가로 무엇을 얻고 무엇을 잃는가. 이 쪽은 그 부호화를 손으로 만들어 보고 열지도와 나란히 견준다.

_확인한 곳 — 이 쪽 [「왜 하필 타원인가」](#storybox-1) 상자와 그 출처 줄_

</div>

타원 그림은 상관행렬을 시각화할 때 색으로 부호화하는 열지도의 대안이 된다. 행렬의 각 칸을 타원으로 나타내고 그 모양(납작한 정도)이 상관의 크기를, 방향(기울기)이 부호를 부호화한다. 타원의 전체 크기에는 정보를 싣지 않는다. 회색조 출판물에 특히 유용하고 색각 이상이 있는 독자도 읽을 수 있다.

---

## 1. 타원 부호화

타원의 기하와 상관의 대응은 다음과 같다.

| 상관 | 타원 모양 | 회전 |
|:---:|:---|:---:|
| $r = +1$ | 가는 선(퇴화한 타원) | $+45°$ |
| $0 < r < 1$ | 좁은 타원 | $+45°$ |
| $r = 0$ | 원 | $0°$ |
| $-1 < r < 0$ | 좁은 타원 | $-45°$ |
| $r = -1$ | 가는 선(퇴화한 타원) | $-45°$ |

핵심 착상은 타원의 **이심률**이 $|r|$을, **방향**이 $r$의 부호를 부호화한다는 것이다. 완전한 원은 상관이 0임을 뜻하고, $|r| \to 1$이면 타원이 선으로 붕괴한다.

---

## 2. 타원의 구성

상관값 $r_{ij}$에 대한 타원의 모수는 다음과 같다.

- **너비**: $w = 1 + \delta$ (거의 일정)
- **높이**: $h = 1 - |r_{ij}| - \delta$ ($|r_{ij}|$가 커질수록 줄어든다)
- **각도**: $\theta = 45° \cdot \text{sign}(r_{ij})$

여기서 $\delta$는 작은 상수이고 아래 코드는 $\delta = 0.01$ 을 쓴다($r = \pm 1$ 에서 이 값이 높이를 음수로 만든다는 점은 보기 1 (3)이 다룬다). 너비와 높이의 비가 이심률을 정하고, 회전각이 양의 상관과 음의 상관을 구별한다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 타원으로 상관행렬 그리기. 코드는 칸마다 너비 $w = 1.01$, 높이 $h = 0.99 - \lvert r\rvert$, 각도 $45^\circ\cdot\operatorname{sign}(r)$ 인 타원을 놓는다.

**(1)** 이 부호화에서 타원의 **가로세로비**를 $\lvert r\rvert$ 의 함수로 적으시오.

**(2)** 한편 분산이 같은 이변량 정규분포의 **등밀도 타원**은 축비가 $\sqrt{(1+\lvert r\rvert)/(1-\lvert r\rvert)}$ 다(12.1절 [상관의 이해](../../ch12/linear_regression/understanding.md) 보기 1). 두 부호화를 $\lvert r\rvert = 0,\ 0.3,\ 0.5,\ 0.8,\ 0.97$ 에서 견주시오. **작은 상관을 눈에 보이게 하는 데 어느 쪽이 나은가.**

**(3)** 대각선 칸($r = 1$)에서 $h$ 는 얼마인가. 문제가 없는가.

**(4)** 함수를 짜시오.

</div>

??? success "풀이"

    **(1) 가로세로비.** 너비가 $1.01$ 로 고정이고 높이가 $0.99 - \lvert r\rvert$ 이므로

    $$
    \text{가로세로비} = \frac{1.01}{\lvert\,0.99 - \lvert r\rvert\,\rvert}
    $$

    다. $\lvert r\rvert = 0$ 이면 $1.01/0.99 = 1.02$ 로 거의 원이고, $\lvert r\rvert \to 0.99$ 면 분모가 $0$ 으로 가서 **발산한다.**

    **(2) 두 부호화는 다른 곡선이다.** 수를 넣어 본다.

    | $\lvert r\rvert$ | 코드의 비 $\dfrac{1.01}{0.99-\lvert r\rvert}$ | 참 타원 $\sqrt{\dfrac{1+\lvert r\rvert}{1-\lvert r\rvert}}$ |
    |---:|---:|---:|
    | $0$ | $1.020$ | $1.000$ |
    | $0.3$ | $1.464$ | $1.363$ |
    | $0.5$ | $2.061$ | $1.732$ |
    | $0.8$ | $5.316$ | $3.000$ |
    | $0.97$ | $50.5$ | $8.10$ |

    **큰 $\lvert r\rvert$ 에서 코드 쪽이 훨씬 가파르다.** $\lvert r\rvert = 0.8$ 에서 이미 $5.3$ 대 $3.0$ 이고, $0.97$ 에서는 $50$ 대 $8$ 로 여섯 배 차이다. 코드의 분모가 $0.99-\lvert r\rvert$ 로 **일차로** 사라지는 반면 참 타원의 비는 $\sqrt{2/(1-\lvert r\rvert)}$ 꼴로 **제곱근으로** 느리게 자라기 때문이다.

    **그러나 작은 상관을 보이는 데에는 어느 쪽도 쓸모가 없다.** $\lvert r\rvert = 0.3$ 에서 코드는 $1.46$, 참 타원은 $1.36$ 이다. 가로세로비 $1.4$ 짜리 타원은 **눈으로 원과 거의 구별되지 않는다.** 단축이 장축의 $70\%$ 쯤이기 때문이다.

    **이것이 타원 그림의 가장 큰 한계다.** $\lvert r\rvert \le 0.3$ 구간이 전부 "동그란 것" 으로 뭉개진다. 그런데 실제 분석에서 흥미로운 상관은 흔히 바로 그 구간에 있다. 다행히 이 코드는 **색도 함께** 쓰므로($\texttt{array=M.ravel()}$), 모양으로 안 보이는 것을 색이 보완한다. 모양만으로 읽어야 하는 흑백 인쇄에서는 약한 상관이 사라진다는 점을 알고 써야 한다.

    **(3) 대각선에서 높이가 음수가 된다.** $r = 1$ 이면

    $$
    h = 0.99 - 1 = -0.01
    $$

    로 **음수**다. 타원의 방정식에는 높이가 제곱으로 들어가므로 `matplotlib` 은 $\lvert h\rvert = 0.01$ 인 타원을 그리고, 결과적으로 가로세로비 $101$ 짜리 선분이 나온다. 보기에는 멀쩡하지만 **의도한 것이 아니라 우연히 맞은 것**이다.

    $\lvert r\rvert > 0.99$ 인 칸은 모두 같은 처지다. 높이가 음수가 되어 그 절댓값으로 그려지므로, $0.99$ 를 사이에 두고 마주 선 두 값 $\lvert r\rvert = 0.995$ 와 $\lvert r\rvert = 0.985$ 의 높이가 똑같이 $0.005$ 가 되어 **구별되지 않는다.** 안전하게 쓰려면 `h = np.maximum(1 - np.abs(M).ravel(), 0.01)` 처럼 아래에서 잘라 주는 편이 낫다.

    **(4) 함수.**

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection
    from matplotlib.colors import Normalize

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False


    def plot_corr_ellipses(data, figsize=None, **kwargs):
        """상관행렬을 타원 격자로 그린다.

        칸마다 타원 하나를 놓는다. 타원이 납작할수록 상관이 강하고, 원에
        가까울수록 약하다. 기울기의 방향이 부호를 나타낸다. 색과 모양이
        같은 정보를 두 번 실어 주므로 흑백으로 인쇄해도 읽힌다.
        """
        M = np.array(data)
        fig, ax = plt.subplots(1, 1, figsize=figsize,
                               subplot_kw={'aspect': 'equal'})
        ax.set_xlim(-0.5, M.shape[1] - 0.5)
        ax.set_ylim(-0.5, M.shape[0] - 0.5)
        ax.invert_yaxis()

        # 칸의 중심 좌표. [::-1] 로 (행, 열)을 (x, y) 순서로 뒤집는다.
        xy = np.indices(M.shape)[::-1].reshape(2, -1).T

        # 너비는 고정하고 높이만 |r| 에 따라 줄인다. r=1 이면 선분처럼 납작해지고
        # r=0 이면 원이 된다. 기울기는 부호를 따라 ±45도로 놓는다.

        w = np.ones_like(M).ravel() + 0.01
        h = 1 - np.abs(M).ravel() - 0.01
        a = 45 * np.sign(M).ravel()

        ec = EllipseCollection(
            widths=w, heights=h, angles=a,
            units='x', offsets=xy,
            norm=Normalize(vmin=-1, vmax=1),
            offset_transform=ax.transData,
            array=M.ravel(),
            **kwargs
        )
        ax.add_collection(ec)

        if isinstance(data, pd.DataFrame):
            ax.set_xticks(np.arange(M.shape[1]))
            ax.set_xticklabels(data.columns, rotation=90)
            ax.set_yticks(np.arange(M.shape[0]))
            ax.set_yticklabels(data.index)

        return ec, ax
    ```

    (2)의 두 곡선을 수로 확인한다.

    ```python
    import numpy as np

    print("  |r|     코드의 비    참 타원     h = 0.99-|r|")
    for r in (0.0, 0.3, 0.5, 0.8, 0.97, 1.0):
        h = 0.99 - r
        enc = 1.01 / abs(h)
        tru = np.sqrt((1 + r) / (1 - r)) if r < 1 else np.inf
        print(f"{r:5.2f}   {enc:10.3f}  {tru:9.3f}      {h:+.3f}")
    ```

    출력:

    ```
      |r|     코드의 비    참 타원     h = 0.99-|r|
     0.00        1.020      1.000      +0.990
     0.30        1.464      1.363      +0.690
     0.50        2.061      1.732      +0.490
     0.80        5.316      3.000      +0.190
     0.97       50.500      8.103      +0.020
     1.00      101.000        inf      -0.010
    ```

    (2)의 표가 그대로 나온다. $\lvert r\rvert = 0.3$ 에서 두 비가 $1.464$ 와 $1.363$ 으로 **둘 다 $1.5$ 에 못 미친다.** 단축이 장축의 $68\%$ 와 $73\%$ 이니 눈으로는 원과 다름없다.

    마지막 줄이 (3)이다. $h = -0.010$ 으로 **음수**다. 그래도 그림이 그려지는 것은 타원 방정식이 높이를 제곱으로 쓰기 때문이고, 설계가 옳아서가 아니다.


<div class="storybox" markdown id="storybox-1">

**그림으로 보는 통계학 1.** 왜 하필 타원인가 — 그것이 상관이 그리는 모양이다

$\S 2$ 의 부호화를 다시 보자. 너비를 거의 $1$ 로 두고 높이를 $1 - \lvert r \rvert$ 로
줄이고 각도를 $\pm 45°$ 로 기울인다. 수를 그림으로 옮기는 **약속**처럼 보인다. 네모의
크기나 막대의 길이로 해도 되었을 텐데 왜 타원인가.

$1996$ 년에 **던컨 머독**과 **에드워드 차우**가 이 그림을 처음 제안할 때의 답은 약속이
아니었다(「큰 상관행렬의 그림 표시」, 『The American Statistician』 $50$ 권 $178$–$180$ 쪽).
그들이 각 칸에 그린 타원은 **상관이 바로 그 값인 이변량 정규분포의 등고선**이다.
임의로 고른 모양이 아니라, 그 상관을 가진 자료가 **실제로 그리는 모양**을 칸에 넣은
것이다. 열지도의 색은 수를 색으로 바꾸는 약속이지만 타원은 그렇지 않다 — 산점도(scatter plot)를
축소해 넣은 것에 가깝다.

그러면 축비가 자동으로 정해진다. 상관이 $r$ 인 등밀도 타원의 장축 대 단축은

$$
\sqrt{\frac{1 + \lvert r \rvert}{1 - \lvert r \rvert}}
$$

이고, 이것이 바로 위 보기 $1$ 의 $(2)$ 가 이 쪽의 부호화와 견주라고 하는 수다. 두 식이
같지 않다는 것이 그 문항의 답이고, 이 쪽이 쓰는 부호화는 원래 제안을 **계산이 쉬운
쪽으로 단순화한 것**이다. 작은 $\lvert r \rvert$ 에서는 두 모양이 가깝지만 큰
$\lvert r \rvert$ 에서는 갈린다 — 등밀도 타원은 $r = 0$ 에서 정확히 원이 되고 축비가
$1$ 인데, 높이를 $1 - \lvert r \rvert$ 로 두는 부호화도 $r = 0$ 에서 원이 되지만 거기서
납작해지는 속도가 다르다($\lvert r \rvert = 0.8$ 에서 $5.3$ 대 $3.0$).

개요가 적은 두 가지 쓸모 — 회색조 인쇄와 색각 이상 독자 — 는 이 선택에서 따라 나온
것이다. **모양으로 부호화하면 색을 쓰지 않아도 된다.** 그 뒤로 이 방식은 상관행렬
그림을 그리는 여러 패키지에 들어갔고, 오늘 「상관 타원」이라 부르는 것은 거의 모두
$1996$ 년의 이 세 쪽에서 왔다.

_확인한 곳 — 머독과 차우의 $1996$ 년 논문이 『The American Statistician』 $50$ 권
$178$–$180$ 쪽의 「A Graphical Display of Large Correlation Matrices」라는 것, 그들이
칸마다 그린 타원의 모양을 **상관이 그 값인 이변량 정규분포의 등고선**으로 삼았다는 것,
그리고 타원의 이심률이 상관값에 맞추어 정해진다는 것을 확인했다. 축비 식과 두 부호화의
비교는 이 쪽에서 직접 계산한 값이다_

</div>

---

## 3. 모의 자료 보기

상관된 변수 다섯 개를 만들어 타원 그림으로 상관 구조를 시각화한다.

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 업종 수익률 자료로 그려 보기. 독립인 $z_1, z_2, e \sim N(0,1)$ 과 독립인 $x_5 \sim N(0,1)$ 로 다섯 변수를 만든다.

$$
\begin{aligned}
x_1 &= z_1 & &(\text{Tech}) \\
x_2 &= 0.8z_1 + 0.2z_2 & &(\text{Finance}) \\
x_3 &= -0.6z_1 + 0.7e & &(\text{Utilities}) \\
x_4 &= 0.3z_1 + 0.7z_2 & &(\text{Energy}) \\
x_5 &= \text{독립} & &(\text{Commodity})
\end{aligned}
$$

**(1)** 열 쌍의 **모상관**을 닫힌 꼴로 구하시오.

**(2)** $n = 200$ 표본의 상관과 견주시오. 표준오차 $(1-\rho^2)/\sqrt n$ 에 비추어 그 차이가 우연의 범위인지 판정하시오.

**(3)** 위 식에서 $x_2$ 에 붙은 계수가 $0.8$, $x_3$ 에 붙은 것이 $-0.6$ 이다. 그 두 수를 **그대로 상관으로 읽으면** 맞는가. 그림으로도 판정할 수 있는가.

**(4)** 코드로 확인하시오.

</div>

??? success "풀이"

    **(1) 모상관.** 네 원천 $z_1, z_2, e, x_5$ 가 독립이고 분산이 모두 1 이므로 분산과 공분산이 계수의 내적으로 바로 나온다.

    $$
    \operatorname{Var}(x_1) = 1, \quad
    \operatorname{Var}(x_2) = 0.8^2+0.2^2 = 0.68, \quad
    \operatorname{Var}(x_3) = 0.6^2+0.7^2 = 0.85,
    $$

    $$
    \operatorname{Var}(x_4) = 0.3^2+0.7^2 = 0.58, \quad
    \operatorname{Var}(x_5) = 1
    $$

    공분산은 $z_1$ 계수끼리, $z_2$ 계수끼리 곱해 더하면 된다($e$ 는 $x_3$ 에만 있다).

    $$
    \rho_{12} = \frac{0.8}{\sqrt{0.68}} = 0.9701,
    \qquad
    \rho_{13} = \frac{-0.6}{\sqrt{0.85}} = -0.6508,
    \qquad
    \rho_{14} = \frac{0.3}{\sqrt{0.58}} = 0.3939
    $$

    $$
    \rho_{23} = \frac{0.8 \times (-0.6)}{\sqrt{0.68 \times 0.85}} = \frac{-0.48}{0.7603} = -0.6314,
    \qquad
    \rho_{24} = \frac{0.8\cdot0.3 + 0.2\cdot0.7}{\sqrt{0.68 \times 0.58}} = \frac{0.38}{0.6280} = 0.6051
    $$

    $$
    \rho_{34} = \frac{(-0.6)(0.3)}{\sqrt{0.85 \times 0.58}} = \frac{-0.18}{0.7021} = -0.2564
    $$

    $x_5$ 는 다른 넷과 독립이므로 $\rho_{15} = \rho_{25} = \rho_{35} = \rho_{45} = 0$ 이다. 모상관행렬은

    $$
    \begin{array}{l|rrrrr}
     & \text{Tech} & \text{Finance} & \text{Util} & \text{Energy} & \text{Comm} \\ \hline
    \text{Tech} & 1 & 0.9701 & -0.6508 & 0.3939 & 0 \\
    \text{Finance} & & 1 & -0.6314 & 0.6051 & 0 \\
    \text{Utilities} & & & 1 & -0.2564 & 0 \\
    \text{Energy} & & & & 1 & 0 \\
    \text{Commodity} & & & & & 1
    \end{array}
    $$

    다.

    **(2) 표본과 이론.** 다섯 변수는 결합정규이므로 각 쌍이 이변량 정규이고, 그때 표본상관의 큰 표본 근사 표준오차가 $(1-\rho^2)/\sqrt n$ 이다. $n = 200$ 이므로 $\operatorname{SE}(r) \approx (1-\rho^2)/\sqrt{200}$ 이다.

    | 쌍 | 표본 $r$ | 이론 $\rho$ | 차 | SE | 차/SE |
    |---|---:|---:|---:|---:|---:|
    | Tech–Finance | $+0.9684$ | $+0.9701$ | $-0.0017$ | $0.0042$ | $-0.41$ |
    | Tech–Utilities | $-0.6870$ | $-0.6508$ | $-0.0363$ | $0.0408$ | $-0.89$ |
    | Tech–Energy | $+0.4484$ | $+0.3939$ | $+0.0545$ | $0.0597$ | $+0.91$ |
    | Tech–Commodity | $+0.0654$ | $0$ | $+0.0654$ | $0.0707$ | $+0.92$ |
    | Finance–Utilities | $-0.6690$ | $-0.6314$ | $-0.0376$ | $0.0425$ | $-0.89$ |
    | Finance–Energy | $+0.6570$ | $+0.6051$ | $+0.0519$ | $0.0448$ | $+1.16$ |
    | Finance–Commodity | $+0.0364$ | $0$ | $+0.0364$ | $0.0707$ | $+0.51$ |
    | Utilities–Energy | $-0.3212$ | $-0.2564$ | $-0.0648$ | $0.0661$ | $-0.98$ |
    | Utilities–Commodity | $+0.0392$ | $0$ | $+0.0392$ | $0.0707$ | $+0.55$ |
    | Energy–Commodity | $-0.0673$ | $0$ | $-0.0673$ | $0.0707$ | $-0.95$ |

    **열 쌍 모두 $1.2$ 표준오차 안쪽이다.** 모의가 의도대로 되었다.

    눈여겨볼 것은 **표준오차가 $\rho$ 에 따라 크게 다르다**는 점이다. Tech–Finance 는 $\rho$ 가 $1$ 에 가까워 [SE](../../glossary.md#se) 가 $0.0042$ 에 지나지 않는 반면, Commodity 가 끼는 네 쌍은 $\rho = 0$ 이라 SE 가 $0.0707$ 로 **열일곱 배**다. 그래서 Commodity 열의 표본 상관이 $\pm0.07$ 쯤 흔들리는 것은 당연한 일이고, 그림에서 그 칸들이 완전한 원이 아닌 것도 그 때문이다.

    **(3) 계수를 상관으로 읽으면 틀린다.**

    | | 계수 | 이론 $\rho$ | 표본 $r$ |
    |---|---:|---:|---:|
    | Tech–Finance | $\approx 0.8$ | $0.9701$ | $0.9684$ |
    | Tech–Utilities | $\approx -0.6$ | $-0.6508$ | $-0.6870$ |

    $0.8$ 과 $-0.6$ 은 자료를 만들 때 $z_1$ 에 곱한 **계수**이지 상관이 아니다. 둘을 섞는 것이 이 보기에서 가장 쉽게 저지르는 잘못이다. 상관은 분모에 $\sqrt{\operatorname{Var}}$ 가 들어가는데, $x_2$ 의 분산이 $0.68 < 1$ 이라 나누면 값이 **커진다.**

    $$
    \rho_{12} = \frac{0.8}{\sqrt{0.68}} = \frac{0.8}{0.8246} = 0.9701
    $$

    Tech–Utilities 도 $-0.6/\sqrt{0.85} = -0.6508$ 로 $-0.6$ 보다 조금 세다. 공교롭게 이쪽은 차이가 작아 계수를 그대로 읽어도 대충 맞아 보이지만, Tech–Finance 는 $0.8$ 과 $0.97$ 로 전혀 다르다.

    **그림이 계수보다 정직하다.** 그림의 Tech–Finance 칸은 대각선의 $r = 1$ 칸과 거의 구별되지 않는 가는 선이다. 보기 1 (2)의 표에 따르면 $\lvert r\rvert = 0.8$ 이면 가로세로비가 $5.3$ 이라 아직 눈에 띄는 타원이어야 하는데, 실제 그림은 가로세로비 $1.01/(0.99-r) = 46.9$ 짜리 선분이다(아래 출력의 마지막 줄. 반올림 전의 $r$ 로 계산했으므로 $0.9684$ 를 넣은 $46.8$ 과 끝자리가 다르다). **눈으로만 봐도 $0.8$ 이 아니다.**

    **(4) 수치적으로.**

    ```python
    np.random.seed(42)
    n = 200

    # 업종별 수익률을 흉내 낸 자료다. 공통 요인 z1 을 섞는 비율로 상관을 만든다.
    z1 = np.random.randn(n)
    z2 = np.random.randn(n)

    x1 = z1
    x2 = 0.8 * z1 + 0.2 * z2
    x3 = -0.6 * z1 + np.random.randn(n) * 0.7
    x4 = 0.3 * z1 + 0.7 * z2
    x5 = np.random.randn(n)

    df = pd.DataFrame(
        np.column_stack([x1, x2, x3, x4, x5]),
        columns=['Tech', 'Finance', 'Utilities', 'Energy', 'Commodity']
    )

    corr_matrix = df.corr()

    ec, ax = plot_corr_ellipses(corr_matrix, figsize=(6, 5), cmap='bwr_r')
    plt.colorbar(ec, ax=ax, label='Correlation Coefficient')
    ax.set_title('Correlation Matrix: Ellipse Visualization')
    plt.tight_layout()
    plt.show()
    ```

    ![업종 수익률 상관행렬의 타원 그림](./img/correlation_ellipses_82.png)

    대각선 위아래가 거울상이고, Tech–Finance 칸이 대각선 칸과 거의 같은 가는 선이다. Utilities 가 Tech·Finance·Energy 와 만나는 칸은 $-45^\circ$ 로 기운 빨간 타원, Commodity 행·열은 거의 완전한 원이다.

    이제 (1)\~(3)의 수를 확인한다.

    ```python
    import numpy as np
    import pandas as pd

    names = ['Tech', 'Finance', 'Utilities', 'Energy', 'Commodity']

    # (1) 계수행렬로부터 모상관을 닫힌 꼴로.  행 = 변수, 열 = (z1, z2, e, x5)
    A = np.array([[ 1.0, 0.0, 0.0, 0.0],
                  [ 0.8, 0.2, 0.0, 0.0],
                  [-0.6, 0.0, 0.7, 0.0],
                  [ 0.3, 0.7, 0.0, 0.0],
                  [ 0.0, 0.0, 0.0, 1.0]])
    S = A @ A.T
    d = np.sqrt(np.diag(S))
    R = S / np.outer(d, d)
    print("분산", np.round(np.diag(S), 4))
    print("모상관\n", pd.DataFrame(np.round(R, 4), index=names, columns=names))

    # (2) 표본과 견주기
    np.random.seed(42)
    n = 200
    z1, z2 = np.random.randn(n), np.random.randn(n)
    cols = [z1, 0.8 * z1 + 0.2 * z2, -0.6 * z1 + np.random.randn(n) * 0.7,
            0.3 * z1 + 0.7 * z2, np.random.randn(n)]
    C = pd.DataFrame(np.column_stack(cols), columns=names).corr().values

    print("\n쌍                     표본      이론       차      SE   차/SE")
    for i in range(5):
        for j in range(i + 1, 5):
            s, th = C[i, j], R[i, j]
            se = (1 - th**2) / np.sqrt(n)
            print(f"{names[i]:9s}-{names[j]:9s} {s:+.4f}  {th:+.4f}  {s - th:+.4f}"
                  f"  {se:.4f}  {(s - th) / se:+.2f}")

    # (3) 계수를 상관으로 읽으면 얼마나 틀리는가
    print(f"\nTech-Finance   계수 0.8   이론 {R[0, 1]:.4f}   표본 {C[0, 1]:.4f}")
    print(f"Tech-Utilities 계수 -0.6  이론 {R[0, 2]:.4f}   표본 {C[0, 2]:.4f}")
    print(f"0.8 / sqrt(0.68) = {0.8 / np.sqrt(0.68):.4f}")
    print(f"그림의 Tech-Finance 가로세로비 {1.01 / (0.99 - C[0, 1]):.1f}"
          f"   (|r|=0.8 이라면 {1.01 / (0.99 - 0.8):.1f})")
    ```

    출력:

    ```
    분산 [1.   0.68 0.85 0.58 1.  ]
    모상관
                  Tech  Finance  Utilities  Energy  Commodity
    Tech       1.0000   0.9701    -0.6508  0.3939        0.0
    Finance    0.9701   1.0000    -0.6314  0.6051        0.0
    Utilities -0.6508  -0.6314     1.0000 -0.2564        0.0
    Energy     0.3939   0.6051    -0.2564  1.0000        0.0
    Commodity  0.0000   0.0000     0.0000  0.0000        1.0

    쌍                     표본      이론       차      SE   차/SE
    Tech     -Finance   +0.9684  +0.9701  -0.0017  0.0042  -0.41
    Tech     -Utilities -0.6870  -0.6508  -0.0363  0.0408  -0.89
    Tech     -Energy    +0.4484  +0.3939  +0.0545  0.0597  +0.91
    Tech     -Commodity +0.0654  +0.0000  +0.0654  0.0707  +0.92
    Finance  -Utilities -0.6690  -0.6314  -0.0376  0.0425  -0.89
    Finance  -Energy    +0.6570  +0.6051  +0.0519  0.0448  +1.16
    Finance  -Commodity +0.0364  +0.0000  +0.0364  0.0707  +0.51
    Utilities-Energy    -0.3212  -0.2564  -0.0648  0.0661  -0.98
    Utilities-Commodity +0.0392  +0.0000  +0.0392  0.0707  +0.55
    Energy   -Commodity -0.0673  +0.0000  -0.0673  0.0707  -0.95

    Tech-Finance   계수 0.8   이론 0.9701   표본 0.9684
    Tech-Utilities 계수 -0.6  이론 -0.6508   표본 -0.6870
    0.8 / sqrt(0.68) = 0.9701
    그림의 Tech-Finance 가로세로비 46.9   (|r|=0.8 이라면 5.3)
    ```

    분산 `[1. 0.68 0.85 0.58 1.]` 과 모상관행렬이 (1)의 손계산과 넷째 자리까지 같다.

    (2)의 열 쌍 모두 $\lvert$차/SE$\rvert \le 1.16$ 이다. SE 열을 보면 $0.0042$ 에서 $0.0707$ 까지 **열일곱 배** 벌어진다. 같은 $n = 200$ 인데도 그렇다.

    (3)이 요점이다. `0.8 / sqrt(0.68) = 0.9701` 한 줄이 계수를 상관으로 읽는 잘못을 설명한다. **$0.8$ 은 계수이고 상관은 $0.97$ 이다.** 마지막 줄은 그림으로도 확인된다. 그려진 타원의 가로세로비가 $46.9$ 인데 $\lvert r\rvert = 0.8$ 이었다면 $5.3$ 이었을 것이다.

---

## 4. 타원 그림 읽기

출력을 살펴보면 다음을 알 수 있다.

- **Tech–Finance**: $+45°$로 기울어진 좁은 타원. 아주 강한 양의 상관($\rho = 0.8/\sqrt{0.68} = 0.9701$)을 나타낸다. $0.8$은 자료를 만들 때 쓴 **계수**이지 상관이 아니다(보기 2).
- **Tech–Utilities**: $-45°$로 기울어진 좁은 타원. 중간 정도의 음의 상관($\rho = -0.6/\sqrt{0.85} = -0.6508$)을 나타낸다.
- **Commodity** 행/열: 거의 원에 가까운 타원. 다른 모든 변수와 상관이 0에 가깝다.
- **대각선**: $r = 1$에 해당하는 퇴화한 타원($+45°$의 선).

---

## 5. 타원이 열지도보다 보여 주는 것

타원 그림은 표준 열지도에 비해 몇 가지 장점이 있다.

1. **회색조 호환성.** 색이 없어도 타원의 모양과 방향이 상관에 대한 정보를 온전히 전달한다.
2. **접근성.** 색각 이상이 있는 독자도 정보 손실 없이 그림을 해석할 수 있다.
3. **이중 부호화.** 크기($|r|$을 이심률로)와 부호($\text{sign}(r)$을 회전으로)를 동시에 부호화한다.

주된 단점은 값이 표시된 열지도에 비해 정확한 수치를 읽기 어렵다는 점이다. 출판물에서는 타원 그림과 상관 수치표를 함께 제시하는 경우가 많다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff med" title="중간"></span>
$r_{12} = 0.9$, $r_{13} = -0.7$, $r_{14} = 0$, $r_{23} = -0.5$, $r_{24} = 0.3$, $r_{34} = -0.2$인 $4 \times 4$ 상관행렬을 손으로 만들어라. 타원 함수로 그리고 타원 모양이 예상과 맞는지 눈으로 확인하라.

</div>

??? success "풀이"

    ```python
    import numpy as np
    import pandas as pd

    corr = np.array([
        [1.0,  0.9, -0.7,  0.0],
        [0.9,  1.0, -0.5,  0.3],
        [-0.7, -0.5,  1.0, -0.2],
        [0.0,  0.3, -0.2,  1.0]
    ])
    df_corr = pd.DataFrame(corr, columns=['A', 'B', 'C', 'D'],
                           index=['A', 'B', 'C', 'D'])

    ec, ax = plot_corr_ellipses(df_corr, figsize=(5, 5), cmap='bwr_r')
    ax.set_title('Hand-crafted Correlation Matrix')
    import matplotlib.pyplot as plt
    plt.colorbar(ec, ax=ax)
    plt.tight_layout()
    plt.show()
    ```

    ![손으로 만든 네 변수 상관행렬을 칸마다 타원으로 그린 격자](./img/correlation_ellipses_140.png)

    $(A, B)$의 타원은 $+45°$로 매우 좁아야 한다(강한 양). $(A, C)$의 타원은 $-45°$로 어느 정도 좁아야 한다(강한 음). $(A, D)$의 타원은 거의 원이어야 한다(상관 0).

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
행렬 $\begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}$은 타당한 상관행렬이지만 $\begin{pmatrix} 1 & 1.2 \\ 1.2 & 1 \end{pmatrix}$은 그렇지 않은 이유를 설명하라. 어떤 행렬이 타당한 상관행렬이 되기 위한 필요충분조건을 진술하라.

</div>

??? success "풀이"

    행렬 $\mathbf{R}$이 타당한 상관행렬일 필요충분조건은 이렇게 된다.

    1. 대칭이다: $R_{ij} = R_{ji}$.
    2. 모든 대각 성분이 1이다: $R_{ii} = 1$.
    3. 모든 비대각 성분이 $|R_{ij}| \le 1$을 만족한다.
    4. 양의 준정부호이다: 모든 $\mathbf{v}$에 대해 $\mathbf{v}^\top \mathbf{R}\, \mathbf{v} \ge 0$.

    첫 번째 행렬은 고윳값이 $1 + 0.9 = 1.9$와 $1 - 0.9 = 0.1$로 모두 음이 아니므로 타당하다.

    두 번째 행렬은 성분 $1.2$가 $|1.2| > 1$이어서 조건 3을 위반한다. 게다가 행렬식이 $1 \cdot 1 - 1.2 \cdot 1.2 = -0.44 < 0$이므로 음의 고윳값을 가져 조건 4도 만족하지 못한다. 상관계수는 코시–슈바르츠 부등식에 의해 $[-1, 1]$에 갇히므로 $r = 1.2$는 불가능하다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
각 타원 안에 상관 수치를 표시하도록 `plot_corr_ellipses` 함수를 고쳐라. $5 \times 5$ 행렬에서 시험하라.

</div>

??? success "풀이"

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection
    from matplotlib.colors import Normalize

    def plot_corr_ellipses_annotated(data, figsize=None, **kwargs):
        M = np.array(data)
        fig, ax = plt.subplots(1, 1, figsize=figsize,
                               subplot_kw={'aspect': 'equal'})
        ax.set_xlim(-0.5, M.shape[1] - 0.5)
        ax.set_ylim(-0.5, M.shape[0] - 0.5)
        ax.invert_yaxis()

        xy = np.indices(M.shape)[::-1].reshape(2, -1).T
        w = np.ones_like(M).ravel() + 0.01
        h = 1 - np.abs(M).ravel() - 0.01
        a = 45 * np.sign(M).ravel()

        ec = EllipseCollection(
            widths=w, heights=h, angles=a,
            units='x', offsets=xy,
            norm=Normalize(vmin=-1, vmax=1),
            offset_transform=ax.transData,
            array=M.ravel(), **kwargs
        )
        ax.add_collection(ec)

        # 칸마다 숫자를 적는다
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f'{M[i, j]:.2f}',
                        ha='center', va='center', fontsize=8)

        if isinstance(data, pd.DataFrame):
            ax.set_xticks(np.arange(M.shape[1]))
            ax.set_xticklabels(data.columns, rotation=90)
            ax.set_yticks(np.arange(M.shape[0]))
            ax.set_yticklabels(data.index)

        return ec, ax

    # 확인
    np.random.seed(42)
    data = np.random.randn(200, 5)
    df = pd.DataFrame(data, columns=[f'V{i}' for i in range(1, 6)])
    ec, ax = plot_corr_ellipses_annotated(df.corr(), figsize=(6, 6),
                                          cmap='bwr_r')
    plt.colorbar(ec, ax=ax)
    plt.tight_layout()
    plt.show()
    ```

    ![독립인 다섯 변수의 상관행렬을 타원으로 그리고 칸마다 상관값을 적은 격자](./img/correlation_ellipses_188.png)

    시험 자료는 서로 독립인 다섯 변수라 비대각 칸의 타원이 모두 원에 가깝고, 대각선 칸만 $r = 1$ 의 선분이다. $|r|$이 커질수록 타원은 $\pm 45^\circ$ 방향으로 길쭉해진다. 등밀도 타원이라면 주축 방향이 상관행렬의 고유벡터이고 축 길이가 고윳값의 제곱근에 비례하지만(연습문제 4), 이 함수의 타원은 그것을 단순화한 부호화라 축 길이가 고윳값을 따르지 않는다(보기 1).

    주석 루프가 모든 $(i, j)$ 성분을 돌며 `ax.text`로 각 타원의 중심에 수치를 놓는다. 타원 시각화의 장점(모양 부호화)과 정확한 수치 가독성을 함께 얻는다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
$2 \times 2$ 상관행렬 $\mathbf{R} = \begin{pmatrix} 1 & r \\ r & 1 \end{pmatrix}$에 대해 $r$로 표현한 고윳값과 고유벡터를 유도하라. 이변량 정규분포 집중타원의 주축이 $\mathbf{R}$의 고유벡터와 일치함을 보여라.

</div>

??? success "풀이"

    특성방정식은

    $$
    \det(\mathbf{R} - \lambda \mathbf{I}) = (1 - \lambda)^2 - r^2 = 0
    $$

    이다. 풀면 $\lambda_1 = 1 + r$, $\lambda_2 = 1 - r$이다.

    $\lambda_1 = 1 + r$에 대해 $(\mathbf{R} - \lambda_1 \mathbf{I})\mathbf{v} = 0$은 $-r v_1 + r v_2 = 0$을 주므로 $\mathbf{v}_1 = \frac{1}{\sqrt{2}}(1, 1)^\top$이다.

    $\lambda_2 = 1 - r$에 대해서도 마찬가지로 $\mathbf{v}_2 = \frac{1}{\sqrt{2}}(1, -1)^\top$이다.

    상관이 $r$인 이변량 정규분포의 집중타원은 $\mathbf{z} = (x, y)^\top$일 때 어떤 상수 $c$에 대한 집합 $\{(x, y) : \mathbf{z}^\top \mathbf{R}^{-1} \mathbf{z} = c\}$이다. 이 타원의 주축은 $\mathbf{R}^{-1}$의 고유벡터(고유벡터를 공유하므로 $\mathbf{R}$의 고유벡터와 같다)이다. 축은 $\frac{1}{\sqrt{2}}(1, 1)^\top$과 $\frac{1}{\sqrt{2}}(1, -1)^\top$ 방향, 즉 $+45°$와 $-45°$ 방향을 가리킨다. 타원 그림이 $\pm 45°$ 회전을 쓰는 이유이다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
변수가 $k$개면 타원 그림에는 $k^2$개의 타원이 들어간다. 그중 몇 개가 중복인가(다른 타원으로부터 알 수 있는가)? 중복이 아닌 타원만 보이는 수정판을 제안하라.

</div>

??? success "풀이"

    상관행렬이 대칭이므로($R_{ij} = R_{ji}$) 위쪽 삼각형과 아래쪽 삼각형은 거울상이다. 대각선은 언제나 $r = 1$을 보여준다. 따라서 개수는 다음과 같다.

    - 전체 타원: $k^2$
    - 대각선(자명하게 $r = 1$): $k$
    - 서로 다른 비대각: $\frac{k(k-1)}{2}$
    - 중복: $k + \frac{k(k-1)}{2} = \frac{k(k+1)}{2}$

    중복이 없는 형태는 아래쪽 삼각형의 $\frac{k(k-1)}{2}$개 타원만 보인다.

    ```python
    def plot_lower_triangle_ellipses(data, figsize=None, **kwargs):
        M = np.array(data)
        k = M.shape[0]
        fig, ax = plt.subplots(figsize=figsize,
                               subplot_kw={'aspect': 'equal'})
        ax.set_xlim(-0.5, k - 0.5)
        ax.set_ylim(-0.5, k - 0.5)
        ax.invert_yaxis()

        # 아래쪽 삼각형만 — 상관행렬은 대칭이라 위쪽은 반복이다
        for i in range(k):
            for j in range(i):
                r = M[i, j]
                from matplotlib.patches import Ellipse
                e = Ellipse(xy=(j, i),
                            width=1.01,
                            height=1 - abs(r) - 0.01,
                            angle=45 * np.sign(r))
                e.set_facecolor(plt.cm.bwr_r((r + 1) / 2))
                ax.add_patch(e)

        if isinstance(data, pd.DataFrame):
            ax.set_xticks(range(k))
            ax.set_xticklabels(data.columns, rotation=90)
            ax.set_yticks(range(k))
            ax.set_yticklabels(data.index)
        plt.tight_layout()
        return ax
    ```

    시각적 혼잡이 줄고 서로 다른 $\binom{k}{2}$개의 상관값에 집중할 수 있다.

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff hard" title="어려움"></span>
연습문제 4의 고유분해를 이어, 타원의 **면적과 축 비율**이 $r$에 어떻게 의존하는지 정량화하라.

</div>

??? success "풀이"
    **$2\times2$ 상관행렬의 고윳값**은 $\lambda_1=1+|r|$, $\lambda_2=1-|r|$이다.

    | 양 | 식 |
    |---|---|
    | **축 비율** | $\sqrt{\lambda_1/\lambda_2}=\sqrt{(1+\lvert r\rvert)/(1-\lvert r\rvert)}$ |
    | **면적** | $\pi c\sqrt{\lambda_1\lambda_2}=\pi c\sqrt{1-r^2}$ |

    여기서 $c=\chi^2_{0.95,\,2}=5.991$이다.

    ```python
    import numpy as np
    from scipy import stats

    c = stats.chi2.ppf(0.95, 2)
    print(f"95% 타원의 임계값 c = χ²(2, 0.95) = {c:.4f}\n")
    print(f"{'r':>6s} {'λ1':>8s} {'λ2':>8s} {'축 비율':>9s} "
          f"{'면적':>10s} {'독립 대비':>10s}")
    for r in [0.0, 0.3, 0.5, 0.7, 0.9, 0.99]:
        l1, l2 = 1 + abs(r), 1 - abs(r)
        print(f"{r:6.2f} {l1:8.3f} {l2:8.3f} {np.sqrt(l1 / l2):9.3f} "
              f"{np.pi * c * np.sqrt(l1 * l2):10.4f} {np.sqrt(l1 * l2):10.4f}")
    ```

    출력:

    ```text
    95% 타원의 임계값 c = χ²(2, 0.95) = 5.9915

         r       λ1       λ2      축 비율         면적      독립 대비
      0.00    1.000    1.000     1.000    18.8227     1.0000
      0.30    1.300    0.700     1.363    17.9558     0.9539
      0.50    1.500    0.500     1.732    16.3010     0.8660
      0.70    1.700    0.300     2.380    13.4421     0.7141
      0.90    1.900    0.100     4.359     8.2046     0.4359
      0.99    1.990    0.010    14.107     2.6553     0.1411
    ```

    **면적이 정확히 $\sqrt{1-r^2}$에 비례한다.**

    $$
    \frac{\text{면적}(r)}{\text{면적}(0)}=\sqrt{\det R}=\sqrt{1-r^2}
    $$

    | $r$ | 축 비율 | 면적 비 |
    |---|---|---|
    | 0.0 | **1.00**(원) | 1.000 |
    | 0.5 | 1.73 | 0.866 |
    | 0.7 | 2.38 | 0.714 |
    | **0.9** | **4.36** | 0.436 |
    | 0.99 | **14.11** | 0.141 |

    **축 비율은 $r$에 훨씬 민감하다.** $r$이 0에서 0.5로 가면 면적은 13% 줄 뿐이지만 **축 비율은 73% 늘어난다**(1.00 → 1.73).

    **이것이 타원 그림이 잘 작동하는 이유**다.

    | 부호화 | 지각 난이도 |
    |---|---|
    | **색의 진하기** | 어렵다(맥락 의존) |
    | **면적** | 중간(과소평가하는 경향) |
    | **길이·기울기** | **쉽다** |

    **사람은 길이와 방향을 가장 정확히 읽는다**(클리블랜드–맥길의 서열). 타원의 **납작한 정도**는 축의 길이 비이므로 정확히 읽힌다.

    **면적은 오히려 $r$에 둔감하다.** $r=0.3$에서 면적이 겨우 4.6% 줄어든다. 그래서 **면적이 아니라 모양이 정보를 나른다.**

    **부호는 기울기로.** 고유벡터가

    $$
    v_1=\frac{1}{\sqrt2}(1,\ \operatorname{sgn}(r))^\top
    $$

    이므로 **장축이 $r>0$이면 $+45^\circ$, $r<0$이면 $-45^\circ$**로 항상 고정이다.

    ```text
    r > 0 :  ╱  방향으로 납작
    r < 0 :  ╲  방향으로 납작
    r = 0 :  ○  원
    ```

    **기울기가 $\pm45^\circ$ 둘뿐**이므로 부호 판별이 매우 쉽다. 이것이 색각 이상 독자에게 유리한 지점이다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff hard" title="어려움"></span>
**신뢰타원과 개별 신뢰구간의 사각형**은 왜 다른가? 포함확률(coverage probability)을 비교하라.

</div>

??? success "풀이"
    **세 영역.**

    | 영역 | 정의 |
    |---|---|
    | **타원** | $\mathbf{d}^TR^{-1}\mathbf{d}\leq\chi^2_{0.95,\,2}$ |
    | **개별 95% 사각형** | $\lvert x\rvert<1.96$ **그리고** $\lvert y\rvert<1.96$ |
    | 본페로니 사각형 | 각 축에 97.5% 구간 |

    ```python
    import warnings
    warnings.filterwarnings("ignore")

    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(28003)
    B = 200_000
    c = stats.chi2.ppf(0.95, 2)
    zb = stats.norm.ppf(1 - 0.025 / 2)
    print(f"{'r':>5s} {'타원':>9s} {'개별 95% 사각형':>15s} {'본페로니 사각형':>15s}")
    for r in [0.0, 0.5, 0.9]:
        z = rng.standard_normal((B, 2))
        x = z[:, 0]
        y = r * z[:, 0] + np.sqrt(1 - r**2) * z[:, 1]
        d = np.column_stack([x, y])
        R = np.array([[1, r], [r, 1]])
        m2 = np.einsum('ij,jk,ik->i', d, np.linalg.inv(R), d)
        print(f"{r:5.1f} {(m2 <= c).mean():9.4f} "
              f"{((np.abs(x) < 1.96) & (np.abs(y) < 1.96)).mean():15.4f} "
              f"{((np.abs(x) < zb) & (np.abs(y) < zb)).mean():15.4f}")
    ```

    출력:

    ```text
        r        타원      개별 95% 사각형        본페로니 사각형
      0.0    0.9492          0.9022          0.9502
      0.5    0.9503          0.9093          0.9540
      0.9    0.9501          0.9300          0.9641
    ```

    **타원만 0.95를 준다.** 이론값은 $D^2 \sim \chi^2_2$ 이므로 $r$ 에 관계없이 정확히 $0.95$ 이고, 세 $r$ 의 모의값이 모두 $0.95$ 에서 $0.001$ 안쪽이다. 반복 $B = 200{,}000$ 의 몬테카를로(Monte Carlo) 표준오차가 $\sqrt{0.95 \times 0.05 / B} \approx 0.0005$ 이므로 그 정도 흔들림은 우연의 범위다.

    | 영역 | $r=0$ | $r=0.9$ |
    |---|---|---|
    | **타원** | **0.949** | **0.950** |
    | 개별 95% 사각형 | **0.902** | 0.930 |
    | 본페로니 사각형 | 0.950 | **0.964** |

    **개별 구간을 겹쳐 놓으면 결합 포함확률이 0.90으로 떨어진다.** $r = 0$ 이면 두 좌표가 독립이라 이론값이 $0.95^2=0.9025$다.

    **본페로니는 반대로 보수적**이다. $r$이 클수록 심해져 $r=0.9$에서 0.964다.

    **왜 그런가 — 상관이 있으면 검정이 덜 독립적**이기 때문이다.

    ```text
    r = 0  : 두 구간이 독립 → 본페로니가 거의 정확 (0.9502)
    r = 0.9: 두 구간이 거의 같은 정보 → 본페로니가 과보정 (0.9641)
    ```

    **타원과 사각형의 모양 차이가 실질적인 결론을 바꾼다.**

    ```text
    r = 0.9 인 경우

      점 (1.8, -1.8) 은
        개별 구간으로는 둘 다 안에 있다  → "이상 없음"
        타원 밖에 멀리 있다              → "매우 이상함"

      두 변수가 같이 움직여야 하는데
      반대로 움직였기 때문이다
    ```

    **반대로 타원 안인데 사각형 밖인 점도 있다.** $r = 0.9$ 에서 $(2.1, 2.1)$은 두 좌표 모두 $1.96$ 을 넘어 사각형 밖이지만, 상관 구조와 맞는 방향이라 $D^2 = (2.1^2 + 2.1^2 - 2 \times 0.9 \times 2.1^2)/0.19 = 4.64 < 5.99$ 로 타원 안이다.

    **실무적 함의 넷.**

    1. **다변량 이상치(outlier) 탐지**는 타원(마할라노비스 거리)으로 한다. 변수별로 보면 놓친다.
    2. **결합 신뢰영역**을 보고할 때 개별 구간의 곱집합을 쓰면 안 된다.
    3. **회귀계수(regression coefficient) 두 개의 결합 검정**도 마찬가지다. $F$ 검정이 타원에 대응한다.
    4. **차원이 커지면 차이가 급격히 벌어진다.** $p=10$이면 $0.95^{10}=0.60$이다.

    **네 번째가 고차원에서 결정적이다.** 서로 독립인 변수 10개를 각각 95% 구간으로 점검하면 **정상 개체의 40%가 "이상"으로 잡힌다.**

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
타원 그림과 **열지도**를 정량적으로 비교하라. 어떤 상황에서 어느 쪽이 나은가?

</div>

??? success "풀이"
    **두 그림이 부호화하는 방식.**

    | 정보 | 열지도 | 타원 그림 |
    |---|---|---|
    | **부호** | 색상(빨강/파랑) | **기울기**($\pm45^\circ$) |
    | **크기** | 색의 진하기 | **납작한 정도** |
    | 0에 가까움 | 흰색 | **원** |
    | $\pm1$에 가까움 | 진한 색 | **선분에 가까움** |

    **지각적 정확도의 서열**(클리블랜드–맥길, 1984).

    ```text
    정확한 쪽 →                           → 부정확한 쪽
    1. 공통 축 위의 위치
    2. 정렬되지 않은 같은 척도 위의 위치
    3. 길이 · 방향 · 각도      ← 타원 그림
    4. 면적
    5. 부피 · 곡률
    6. 명도 · 색의 채도        ← 열지도
    ```

    **타원이 3번, 열지도가 6번**이다. 값을 정확히 읽는 과제에서는 타원이 유리하다.

    **그런데 열지도가 더 널리 쓰인다.** 이유가 있다.

    | 열지도의 장점 | 내용 |
    |---|---|
    | **패턴 인식** | 블록 구조가 **한눈에** |
    | 변수 수 | 50개 이상도 가능 |
    | 익숙함 | 독자가 해석 방법을 안다 |
    | 구현 | `imshow` 한 줄 |

    **타원의 한계.** 변수가 30개를 넘으면 각 타원이 몇 픽셀로 줄어 **모양을 구분할 수 없다.**

    **선택 기준.**

    | 상황 | 권장 |
    |---|---|
    | 변수 5~15개, **값을 읽어야 함** | **타원** |
    | 변수 20개 이상, **패턴 파악** | **열지도** |
    | **흑백 인쇄** | **타원** |
    | **색각 이상 독자** | **타원** 또는 숫자 병기 |
    | 슬라이드·빠른 스캔 | 열지도 |

    **세 번째와 네 번째가 타원의 결정적 장점**이다.

    ```text
    흑백 인쇄에서
      열지도: 빨강과 파랑이 비슷한 회색이 된다 → 부호 소실
      타원:   기울기는 그대로 보인다           → 부호 유지
    ```

    **가장 좋은 방법은 결합**이다.

    | 요소 | 부호화 |
    |---|---|
    | 타원의 **모양** | $\lvert r\rvert$ |
    | 타원의 **기울기** | $r$의 부호 |
    | 타원의 **색** | $r$(중복 부호화) |
    | 칸 안의 **숫자** | 정확한 값 |

    **중복 부호화(redundant encoding)가 접근성의 원칙**이다. 하나의 채널이 막혀도 정보가 전달된다.

    **구현 요령.**

    ```text
    타원의 매개변수 (중심 (i,j) 의 칸에)
      폭   w = 2 · s · √(1+|r|) / √2
      높이 h = 2 · s · √(1-|r|) / √2
      각도 θ = 45° if r > 0 else -45°
      s 는 칸 크기의 절반 정도

    matplotlib.patches.Ellipse((j, i), w, h, angle=θ)
    ```

    **주의 — 크기로 다른 정보를 담지 않는다.** 타원의 전체 크기를 $n$이나 유의성에 연결하면 **모양 판독이 방해**받는다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
**마할라노비스 거리**와 타원의 관계를 확인하고, 다변량 이상치 탐지에 적용하라.

</div>

??? success "풀이"
    **정의.**

    $$
    D^2(\mathbf{x})=(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)
    $$

    **$D^2$의 등고선이 곧 타원**이며, $\mathbf{x}\sim N_p(\boldsymbol\mu,\Sigma)$ 이고 $\boldsymbol\mu$, $\Sigma$ 가 참값이면 $D^2\sim\chi^2_p$다. 표본평균(sample mean)과 표본공분산을 넣으면 이 분포는 $n$ 이 클 때의 근사가 된다.

    ```python
    import warnings
    warnings.filterwarnings("ignore")

    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(28004)
    print("D² 의 분포가 χ²(p) 인가")
    print(f"{'p':>4s} {'평균 D²':>9s} {'이론 p':>8s} {'95 분위':>9s} {'χ²(p,0.95)':>11s}")
    for p in [2, 5, 10]:
        A = rng.standard_normal((p, p))
        S = A @ A.T + p * np.eye(p)
        X = rng.multivariate_normal(np.zeros(p), S, size=200_000)
        D2 = np.einsum('ij,jk,ik->i', X, np.linalg.inv(S), X)
        print(f"{p:4d} {D2.mean():9.4f} {p:8d} {np.quantile(D2, 0.95):9.4f} "
              f"{stats.chi2.ppf(0.95, p):11.4f}")

    print("\n### 변수별 점검 대 마할라노비스 점검")
    r = 0.9
    S = np.array([[1, r], [r, 1]])
    X = rng.multivariate_normal([0, 0], S, size=200_000)
    D2 = np.einsum('ij,jk,ik->i', X, np.linalg.inv(S), X)
    out_m = D2 > stats.chi2.ppf(0.95, 2)
    out_u = (np.abs(X[:, 0]) > 1.96) | (np.abs(X[:, 1]) > 1.96)
    print(f"  정상 자료에서 (r={r})")
    print(f"    마할라노비스로 이상 판정: {out_m.mean():.4f}")
    print(f"    변수별 |z|>1.96 로 판정:  {out_u.mean():.4f}")
    print(f"    둘 다 이상:               {(out_m & out_u).mean():.4f}")
    print(f"    마할라노비스만 이상:      {(out_m & ~out_u).mean():.4f}")
    print(f"    변수별만 이상:            {(~out_m & out_u).mean():.4f}")

    probe = np.array([[1.8, -1.8], [2.4, 2.4], [3.0, 0.0]])
    print(f"\n  특정 점의 판정 (r={r})")
    for pt in probe:
        d2 = pt @ np.linalg.inv(S) @ pt
        print(f"    ({pt[0]:+.1f}, {pt[1]:+.1f}): D²={d2:8.3f} → "
              f"{'타원 밖' if d2 > stats.chi2.ppf(0.95, 2) else '타원 안':>6s},  "
              f"변수별 → {'밖' if np.any(np.abs(pt) > 1.96) else '안'}")
    ```

    출력:

    ```text
    D² 의 분포가 χ²(p) 인가
       p     평균 D²     이론 p     95 분위  χ²(p,0.95)
       2    2.0029        2    5.9949      5.9915
       5    4.9953        5   11.0777     11.0705
      10   10.0214       10   18.3520     18.3070

    ### 변수별 점검 대 마할라노비스 점검
      정상 자료에서 (r=0.9)
        마할라노비스로 이상 판정: 0.0491
        변수별 |z|>1.96 로 판정:  0.0701
        둘 다 이상:               0.0316
        마할라노비스만 이상:      0.0176
        변수별만 이상:            0.0386

      특정 점의 판정 (r=0.9)
        (+1.8, -1.8): D²=  64.800 →   타원 밖,  변수별 → 안
        (+2.4, +2.4): D²=   6.063 →   타원 밖,  변수별 → 밖
        (+3.0, +0.0): D²=  47.368 →   타원 밖,  변수별 → 밖
    ```

    **$D^2$의 평균이 $p$에, 95분위가 $\chi^2_{0.95,\,p}$에 몬테카를로 오차 안에서 맞는다.** 여기서는 $\Sigma$ 의 참값을 썼다.

    **두 판정이 크게 어긋난다.**

    | 판정 | 비율 |
    |---|---|
    | 마할라노비스만 이상 | **1.76%** |
    | 변수별만 이상 | **3.86%** |
    | 둘 다 이상 | 3.16% |

    **두 방법이 서로 다른 5.6%를 잡아낸다.** 겹치는 부분은 3.2%뿐이다.

    **$(+1.8,-1.8)$이 가장 극적인 예**다.

    | 점검 | 결과 |
    |---|---|
    | **변수별** | 둘 다 $\lvert z\rvert<1.96$ → **정상** |
    | **마할라노비스** | $D^2=64.8$(임계값 5.99) → **극단적 이상** |

    **손으로 검산해 보면.** $R^{-1}=\dfrac{1}{1-0.81}\begin{pmatrix}1&-0.9\\-0.9&1\end{pmatrix}$이므로

    $$
    D^2=\frac{1.8^2+1.8^2+2(0.9)(1.8)(1.8)}{0.19}=\frac{12.312}{0.19}=64.8
    $$

    **$r=0.9$이면 두 변수가 같이 움직여야 하는데 정반대로 움직였다.** 변수를 하나씩 보면 절대 보이지 않는다.

    **실무 지침 넷.**

    1. **다변량 자료의 이상치는 $D^2$으로** 찾는다.
    2. **$\Sigma$를 로버스트하게 추정**한다. 이상치가 $\Sigma$를 오염시키면 자기 자신을 숨긴다(가림 효과).
    3. **`sklearn`의 `MinCovDet`**(최소 공분산 행렬식)이 표준 도구다.
    4. **$p$가 크면 $D^2$이 불안정**하다. $n\gg p$가 필요하다.

    ```text
    from sklearn.covariance import MinCovDet
    mcd = MinCovDet(support_fraction=0.75).fit(X)
    d2 = mcd.mahalanobis(X)          # 로버스트한 D²
    ```

    **두 번째가 가장 자주 간과된다.** 표본 공분산으로 계산한 $D^2$은 **이상치가 여럿이면 가림 효과로 그것들을 놓치기 쉽다.**

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff easy" title="쉬움"></span>
타원 그림의 **사용 지침**을 정리하라.

</div>

??? success "풀이"
    **부호화 규칙.** 아래 축 비와 면적은 등밀도 타원(연습문제 4·6)의 것이다. 이 쪽 코드의 단순화한 부호화는 축 비가 $1.01/(0.99-\lvert r\rvert)$ 이고 면적이 $\lvert r\rvert$ 에 대해 일차로 줄어든다(보기 1).

    | 타원의 성질 | 나타내는 것 | 식 |
    |---|---|---|
    | **기울기** | $r$의 **부호** | $+45^\circ$ 또는 $-45^\circ$ |
    | **납작한 정도** | $\lvert r\rvert$ | 축 비 $\sqrt{(1+\lvert r\rvert)/(1-\lvert r\rvert)}$ |
    | 면적 | $\sqrt{1-r^2}$ | **정보가 적다** |
    | 색(선택) | $r$(중복 부호화) | — |

    **핵심 수치 여섯.**

    | 사실 | 값 |
    |---|---|
    | $r=0.9$의 축 비 | **4.36** |
    | $r=0.99$의 축 비 | **14.11** |
    | $r=0.9$의 면적 비 | 0.436 |
    | $r=0.3$의 면적 비 | **0.954**(거의 그대로) |
    | 95% 타원의 임계값($p=2$) | $\chi^2_{0.95,\,2}=5.991$ |
    | 개별 95% 사각형의 결합 포함확률($r=0$) | **$0.95^2=0.9025$** |

    **등밀도 타원의 면적이 $r$에 둔감하다**는 점이 요점이다. $r=0.3$에서 면적이 4.6%밖에 안 줄어들므로, **모양(축 비)이 정보를 나른다.**

    **언제 타원 그림을 쓰나.**

    | 상황 | 타원이 나은가 |
    |---|---|
    | 변수 5~15개 | **그렇다** |
    | **흑백 인쇄** | **그렇다** |
    | **색각 이상 독자** | **그렇다** |
    | 값을 정확히 읽어야 함 | **그렇다** |
    | 변수 30개 이상 | 아니다(열지도) |
    | 슬라이드, 빠른 패턴 스캔 | 아니다 |

    **제작 체크리스트 여섯.**

    ```text
    □ 대각선(r=1)은 가리거나 선분으로 표시
    □ 위쪽 삼각형을 가려 중복 제거
    □ 색을 함께 써서 중복 부호화
    □ 변수가 15개 이하면 숫자도 병기
    □ 타원의 전체 크기는 고정 (다른 정보를 담지 않는다)
    □ 범례에 "기울기 = 부호, 납작함 = 크기"를 명시
    ```

    **다섯 번째를 어기기 쉽다.** "$n$이 클수록 크게" 같은 부호화를 추가하면 모양 판독이 무너진다.

    **타원은 신뢰영역으로도 쓰인다.** 두 용도를 혼동하지 않는다.

    | 용도 | 무엇의 타원인가 |
    |---|---|
    | **상관 행렬 그림** | 각 칸이 $2\times2$ 상관행렬의 **모양** |
    | **신뢰타원** | 두 모수의 **결합 신뢰영역** |
    | **집중타원** | 자료의 95%가 들어가는 영역 |
    | **예측타원** | 새 관측의 95% 영역 |

    **셋째와 넷째의 차이**는 모수 추정의 불확실성 포함 여부다. 표본이 크면 거의 같아진다.

    **흔한 실수 넷.**

    | 실수 | 대가 |
    |---|---|
    | 면적으로 $\lvert r\rvert$를 읽음 | **둔감**($r=0.3$에서 4.6%) |
    | 크기에 다른 정보를 담음 | 모양 판독 방해 |
    | 변수 30개에 타원 그림 | **아무것도 안 보임** |
    | 개별 구간 사각형을 결합영역으로 | 포함확률 0.90 |

    **한 문장.** 타원 그림은 **상관을 색이 아니라 모양으로 부호화**하여 흑백·색각 이상 조건에서도 읽히게 만드는 도구이며, 변수 수가 적당할 때 열지도보다 정확하게 읽힌다.

---

## 정리하며

타원 그림은 **색 대신 모양**으로 상관을 부호화한다.

- **이심률이 $|r|$, 기울기 방향이 부호다.** 원이면 $r=0$, 납작할수록 $|r|$ 이 크며, $|r|\to1$ 에서 선으로 붕괴한다.
- **등밀도 타원으로 그리면 4장의 이변량 정규 등고선과 같은 기하다.** 공분산행렬의 고유분해가 타원의 축을 정한다는 사실이 여기서 시각적으로 쓰인다(연습문제 4). 이 쪽의 코드는 그 축비를 계산이 쉬운 꼴로 단순화했다(보기 1).
- **회색조 인쇄와 색각 이상 독자에게 유리하다.** 색 하나에만 의존하지 않는 부호화이므로 접근성이 좋다.
- **모양이 색보다 늘 읽기 쉬운 것은 아니다.** 형태의 차이가 색의 미세한 차이보다 눈에 잘 들어오지만, **$0$ 근처에서는 거꾸로다** — 들머리의 그림이 보이듯 약한 상관의 타원은 원과 구별되지 않아 $r = 0.1$ 과 $r = 0.0$ 이 같아 보인다. 타원이 이기는 자리는 부호와 중간 이상의 크기이고, 약한 상관을 가르려면 수를 함께 적어야 한다.
- **열지도와 병용하면 좋다.** 타원으로 모양을, 색으로 부호를 함께 주면 읽기가 더 쉬워진다.

다음 절 **[회귀와 상관 그림](regression_correlation_plot.md)**으로 넘어간다. 타원과 열지도가 상관의 **크기**를 보이는 도구라면, 거기서는 그 크기가 **기울기와 잡음** 두 가지에서 나온다는 것을 여덟 설정으로 늘어놓는다.
