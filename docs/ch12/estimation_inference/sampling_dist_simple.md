# 단순 OLS 추정량의 표집분포

## 개요

<div class="leadbox" markdown>

**들어가는 이야기** — 평균적으로 얼마인가와 다음 한 건이 어디인가

「이 조건에서 평균적으로 얼마가 나오는가」와 「다음 한 건이 어디에 떨어지는가」는 다른 물음이다. 섞으면 약속이 깨진다 — 고객에게 범위를 적어 주거나 설비의 여유를 잡는 자리에서는 뒤쪽이 필요한데, 회귀가 기본으로 내놓는 것은 앞쪽이다.

얼마나 다른지는 한 줄 셈으로 나온다. $n = 25$, $\sigma = 1$ 인 자료의 중심에서 **평균반응**의 표준오차는 $\sigma\sqrt{1/n} = 1/\sqrt{25} = 0.200$ 이다. 같은 자리에서 **개별반응**의 표준오차는 근호 안에 $1$ 을 더해 $\sqrt{1 + 1/25} = 1.020$ 이 되고, 그 더한 $1$ 이 새 관측 자체의 변동 $\sigma^2$ 이다. 두 수의 비가 $5.10$ 배다. 앞쪽을 적어 주고 뒤쪽을 약속한 셈이 되면 폭을 다섯 배 좁게 말한 것이 된다.

자료 범위를 벗어난 자리에서는 앞의 것이 $0.507$ 로 두 배 반이 되는데 뒤의 것은 $1.121$ 로 거의 그대로여서 비가 $2.21$ 배로 줄어든다. 중심에서 멀어질 때 커지는 항은 두 식에 똑같이 한 번씩만 들어 있고, 개별반응 쪽에는 $1$ 이 이미 깔려 있어 그 증가분이 묻히는 것이다.

<figure markdown>
![두 칸짜리 그림. 왼쪽은 평균반응과 개별반응의 표준오차를 x 에 따라 그린 두 곡선으로, 자료의 중심에서 0.200 과 1.020 이고 자료 범위 밖에서 0.507 과 1.121 이다. 오른쪽은 두 표준오차의 비를 x 에 따라 그린 곡선으로 중심에서 5.10 배이던 것이 범위 밖에서 2.21 배로 줄어든다](./img/mean_vs_individual_se.png){ width="980" }
  <figcaption markdown>**왼쪽.** 같은 $x$ 에서 두 표준오차가 다른 까닭은 근호 안의 $1$ 하나다 — 새 관측 자체의 변동 $\sigma^2$ 이다. 자료의 중심에서 $0.200$ 과 $1.020$ 이고, 그 $1$ 때문에 개별반응 쪽 곡선은 거의 평평하다. **오른쪽.** 그래서 **두 폭의 비가 자리에 따라 달라진다.** 중심에서 $5.10$ 배이던 것이 자료 범위를 벗어난 자리에서 $2.21$ 배로 줄어든다. 중심에서 멀어질 때 커지는 항 $(x-\bar x)^2/S_{xx}$ 은 두 식에 똑같이 **한 번씩만** 들어 있는데, 개별반응 쪽에는 $1$ 이 이미 깔려 있어 그 증가분이 묻히기 때문이다. 다만 이 두 수는 **직선이 그 밖에서도 맞다**는 가정 위에서만 뜻이 있다.</figcaption>
</figure>

범위 밖의 그 두 수를 「예측이 밖에서도 그만큼 안전하다」로 읽으면 안 된다. 두 식은 **직선이 그 밖에서도 맞다**는 가정 위에서만 뜻이 있고, 그 가정이 틀렸다면 어느 쪽도 그 틀린 만큼을 재지 않는다. 같은 추정값을 놓고 왜 세 가지 표준오차가 나오고, 그 셋은 각각 무엇의 변동을 재는가. 아래 상자가 절편(intercept)과 기울기가 **따로 흔들리지 않는다**는 것까지 따라간다.

</div>

단순선형회귀에서 핵심 추론 결과는 추정된 계수와 예측값의 **표집분포**(sampling distribution)를 아는 데 달려 있다. 고전적 가정 — 선형성, 독립성(independence), 등분산성(homoscedasticity), 오차의 정규성(normality) — 아래에서 이 분포들은 $t$ 분포에 기초한 우아한 닫힌 형태를 갖는다. 이 절은 세 가지 기본 양, 곧 기울기 추정량, 주어진 점에서의 기대반응, 개별 예측반응의 표집분포를 유도한다. 절편 추정량은 둘째 것의 특수한 경우($x_0 = 0$)로 함께 얻는다. 셋이 **같은 한 걸음에서 갈린다** — $\sigma$ 를 모르니 $s$ 로 바꾸는 걸음이고, 그것이 정규를 $t$ 로 만든다. 그 걸음이 왜 허용되는지를 $1$ 절에서 먼저 증명해 두고 셋이 함께 쓴다. 마지막 $6$ 절은 기울기의 검정을 변동의 분해로 다시 적어, 회귀 출력의 $F$ 검정이 그 $t$ 검정과 같은 검정임을 보인다.

---

## 1. 세 정리가 함께 쓰는 사실

아래 세 정리는 모두 같은 꼴이다 — 관심 있는 양에서 참값을 빼고 **$\sigma$ 로** 나누면 표준정규가 되는데, 정작 $\sigma$ 를 모르니 $s$ 로 바꿔 쓴다. 그 한 걸음이 정규를 $t$ 로 바꾼다. **그런데 그 걸음은 공짜가 아니다.** $t$ 분포의 정의가 요구하는 것이 둘이기 때문이다 — 분모에 들어가는 제곱합(sum of squares)이 **카이제곱**이어야 하고, **분자와 독립**이어야 한다. 둘 다 당연하지 않으므로 먼저 세워 둔다.

<div class="thmbox" markdown>

### 보조정리 1. 잔차제곱합의 분포와 독립성 { .thm }

정규오차 단순선형회귀 모형 $y_i = \beta_0 + \beta_1 x_i + \varepsilon_i$, $\varepsilon_i \overset{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ 에서 $x_i$ 가 모두 같지는 않다고 하자. $SSE = \sum_{i=1}^n (y_i - \hat y_i)^2$ 라 쓰면

$$
\frac{SSE}{\sigma^2} \sim \chi^2_{n-2}
$$

이고, $SSE$ 는 $(\hat\beta_0,\ \hat\beta_1)$ 과 **독립**이다. 따라서 $\hat\theta = a\hat\beta_0 + b\hat\beta_1$ 이 평균 $\theta$ 와 분산 $\sigma^2c^2$ 을 가지면

$$
\frac{\hat\theta - \theta}{s\,c} \sim t_{n-2},
\qquad s^2 = \frac{SSE}{n-2}
$$

이다. 분자에 **훈련자료와 독립인 새 오차**가 더해져 있어도 그대로다.

</div>

??? proof "증명"

    **벡터로 옮긴다.** 관측값을 $\mathbf y \in \mathbb R^n$ 으로 쌓고

    $$
    V = \operatorname{span}\{\mathbf 1,\ \mathbf x\} \subseteq \mathbb R^n
    $$

    이라 두자. $x_i$ 가 모두 같지는 않다는 가정이 정확히 $\mathbf 1$ 과 $\mathbf x$ 의 일차독립이므로 $\dim V = 2$ 이고 $\dim V^\perp = n-2$ 다.

    앞 쪽 [최소제곱 추정](least_squares.md) 연습문제 3 이 보인 대로 **최소제곱이 하는 일이 $V$ 로의 직교사영**이다. 적합값이 $\hat{\mathbf y} = P_V\mathbf y$ 이고 잔차가 $\mathbf e = \mathbf y - \hat{\mathbf y} = P_{V^\perp}\mathbf y$ 이므로

    $$
    SSE = \lVert P_{V^\perp}\mathbf y\rVert^2
    $$

    이다.

    **평균벡터가 $V$ 안에 있다.** $E[\mathbf y] = \beta_0\mathbf 1 + \beta_1\mathbf x$ 는 정의상 $V$ 의 원소이므로 $P_{V^\perp}E[\mathbf y] = \mathbf 0$ 이고

    $$
    \mathbf e = P_{V^\perp}\mathbf y = P_{V^\perp}\bigl(E[\mathbf y] + \boldsymbol\varepsilon\bigr) = P_{V^\perp}\boldsymbol\varepsilon
    $$

    이다. **잔차는 오차만 본다** — $\beta_0$ 과 $\beta_1$ 이 무엇이든 그렇다. 이것이 뒤의 두 결론을 모두 가능하게 하는 걸음이다.

    **카이제곱.** $\boldsymbol\varepsilon \sim N(\mathbf 0,\ \sigma^2 I_n)$ 이고 $\dim V^\perp = n-2$ 이므로, 10.1절 [F 검정 절차](../../ch10/anova_one_way/f_test.md)의 보조정리 2(구면정규를 사영하면 — 구면정규는 성분이 서로 독립이고 분산이 같은 정규벡터다)가 곧바로

    $$
    \frac{SSE}{\sigma^2} = \frac{\lVert P_{V^\perp}\boldsymbol\varepsilon\rVert^2}{\sigma^2} \sim \chi^2_{n-2}
    $$

    를 준다. **자유도가 $n-2$ 인 것은 「모수를 둘 추정해서」가 아니라 잔차가 사는 공간의 차원이 $n-2$ 라서**다. 둘은 같은 말이지만 뒤엣것만 증명이 된다.

    **독립성.** $\mathbf 1$ 과 $\mathbf x$ 가 일차독립이므로 적합값 $\hat{\mathbf y} = P_V\mathbf y$ 에서 계수 $(\hat\beta_0, \hat\beta_1)$ 이 **하나로 정해진다.** 그리고

    $$
    P_V\mathbf y = \underbrace{P_V E[\mathbf y]}_{\text{상수}} + P_V\boldsymbol\varepsilon
    $$

    이므로 두 추정량은 결국 $P_V\boldsymbol\varepsilon$ 의 함수다. $V$ 와 $V^\perp$ 이 직교하므로 같은 보조정리의 **벡터판**이 $P_V\boldsymbol\varepsilon$ 과 $P_{V^\perp}\boldsymbol\varepsilon$ 을 독립이라 하고, 각각의 함수인 $(\hat\beta_0,\hat\beta_1)$ 과 $SSE$ 도 독립이다.

    **$t$ 로 맺는다.** $Z = (\hat\theta-\theta)/(\sigma c) \sim N(0,1)$ 이고 $W = SSE/\sigma^2 \sim \chi^2_{n-2}$ 이며 둘이 독립이다. $s = \sigma\sqrt{W/(n-2)}$ 이므로

    $$
    \frac{\hat\theta-\theta}{s\,c}
    = \frac{(\hat\theta-\theta)/(\sigma c)}{s/\sigma}
    = \frac{Z}{\sqrt{W/(n-2)}}
    $$

    이고, 이것이 4.2절 [t 분포](../../ch04/continuous_distributions/student_t.md) 정의 1 그대로다. 분자에 새 오차 $\varepsilon$ 이 더해져 있어도 그것이 훈련자료 전체와 독립이므로 분자는 여전히 정규이고 $SSE$ 와 독립이다. $\square$

!!! note "행렬로 적은 같은 증명"
    모자행렬 $H = X(X^\top X)^{-1}X^\top$ 과 $M = I - H$ 로 적으면 $P_V = H$, $P_{V^\perp} = M$ 이다. 그러면 위의 두 걸음이 각각 **「$M$ 이 계수 $n-2$ 인 대칭 멱등행렬」**과 **「$X^\top M = O$」**가 된다. 그 꼴은 부록 A.4 [표집분포 (단순 최소제곱)](../../ch00/linalg_regression/linalg_statistics/sampling_dist_simple_ols.md) 정리 3 에 적혀 있고, 설명변수(explanatory variable)가 여럿인 경우로 글자 하나 바꾸지 않고 넘어간다 — 그때는 설계행렬의 열이 $p$ 개라 $\dim V = p$ 이므로 자유도가 $n-p$ 가 될 뿐이다.

---

## 2. 기울기 추정량

<div class="thmbox" markdown>

### 정리 1. 기울기 추정량의 t 분포 { .thm }

정규오차 단순선형회귀 모형 아래에서

$$
\frac{\hat{\beta}_1 - \beta_1}{s\sqrt{\dfrac{1}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim t_{n-2}
$$

이다.

</div>

??? proof "증명"


    **1단계: 모형 가정.** 단순선형회귀 모형을 생각하자.

    $$
    y_i = \beta_0 + \beta_1 x_i + \varepsilon_i
    $$

    여기서 $\varepsilon_i \overset{\text{i.i.d.}}{\sim} N(0, \sigma^2)$이다.

    **2단계: [OLS](../../glossary.md#ols) 추정량.** $\beta_1$의 최소제곱 추정량은

    $$
    \hat{\beta}_1 = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2}
    $$

    **3단계: $\hat\beta_1$ 은 $y_i$ 들의 선형결합이다.** $\sum_i (x_i-\bar x)\bar y = \bar y \sum_i (x_i - \bar x) = 0$ 이므로 분자에서 $\bar y$ 가 통째로 빠진다. $S_{xx} = \sum_i (x_i-\bar x)^2$ 이라 쓰면

    $$
    \hat\beta_1 = \frac{\sum_i (x_i-\bar x)(y_i - \bar y)}{S_{xx}} = \sum_{i=1}^n c_i\, y_i,
    \qquad c_i = \frac{x_i - \bar x}{S_{xx}}
    $$

    이다. **가중치 $c_i$ 는 $x$ 만으로 정해지는 상수**이고 셋을 만족한다.

    $$
    \sum_i c_i = 0,
    \qquad
    \sum_i c_i x_i = \frac{\sum_i (x_i-\bar x)x_i}{S_{xx}} = \frac{S_{xx}}{S_{xx}} = 1,
    \qquad
    \sum_i c_i^2 = \frac{S_{xx}}{S_{xx}^2} = \frac{1}{S_{xx}}
    $$

    (가운데 식은 $\sum_i (x_i-\bar x)x_i = \sum_i (x_i-\bar x)^2$ 을 썼다. $\sum_i (x_i - \bar x)\bar x = 0$ 이기 때문이다.)

    **$\bar y$ 를 먼저 빼는 까닭 — 흔한 실수.** 분자를 $\sum_i (x_i-\bar x)(y_i-\bar y)$ 그대로 두고, $y_i - \bar y$ 의 분산을 $y_i$ 와 $\bar y$ 가 독립인 것처럼 $\sigma^2 + \sigma^2/n$ 으로 놓으면 $\operatorname{Var}(\hat\beta_1) = \sigma^2(1 + 1/n)/S_{xx}$ 가 나온다. 두 군데가 틀렸다. $\bar y$ 는 $y_i$ 를 품고 있어 $y_i$ 와 독립이 아니고(실제로 $\operatorname{Var}(y_i - \bar y) = \sigma^2(1 - 1/n)$ 이다), 항끼리도 같은 $\bar y$ 를 나눠 쓰므로 서로 독립이 아니다. 위처럼 $\bar y$ 를 통째로 빼 버리면 남는 $y_i$ 들은 서로 독립이어서 그런 셈이 필요 없고, $1/n$ 은 어디에도 나타나지 않는다 — 바로 아래의 답 $\sigma^2/S_{xx}$ 이다.

    **평균과 분산이 거기서 바로 나온다.** $y_i$ 가 서로 독립이고 $E[y_i] = \beta_0 + \beta_1 x_i$, $\operatorname{Var}(y_i) = \sigma^2$ 이므로

    $$
    E[\hat\beta_1] = \sum_i c_i(\beta_0 + \beta_1 x_i) = \beta_0\underbrace{\sum_i c_i}_{0} + \beta_1\underbrace{\sum_i c_i x_i}_{1} = \beta_1
    $$

    $$
    \operatorname{Var}(\hat\beta_1) = \sum_i c_i^2\,\operatorname{Var}(y_i) = \sigma^2\sum_i c_i^2 = \frac{\sigma^2}{S_{xx}}
    $$

    이다. 독립인 정규확률변수의 선형결합은 다시 정규이므로

    $$
    \hat{\beta}_1 \sim N\!\left(\beta_1,\; \frac{\sigma^2}{S_{xx}}\right)
    $$

    이다. **$x$ 가 넓게 퍼질수록 $S_{xx}$ 가 커져 분산이 줄어든다**는 것이 여기서 읽힌다.

    **4단계: $\sigma$를 알 때의 표준화.** 참 표준편차로 나누면 표준정규가 된다.

    $$
    \frac{\hat{\beta}_1 - \beta_1}{\sigma\sqrt{\dfrac{1}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim N(0, 1)
    $$

    **5단계: $\sigma^2$의 추정.** $\sigma^2$을 모르므로 불편추정량(unbiased estimator)을 쓴다.

    $$
    s^2 = \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{n - 2}
    $$

    **6단계: 대입.** $\sigma$ 자리에 $s$ 를 적어 넣으면 쓰고 싶은 양이 나온다. **아직 분포는 모른다.**

    $$
    \frac{\hat{\beta}_1 - \beta_1}{s\sqrt{\dfrac{1}{\sum_{i=1}^n(x_i - \bar{x})^2}}}
    $$

    **7단계: 보조정리 1 이 그 분포를 준다.** $\hat\theta = \hat\beta_1$ 은 $a = 0$, $b = 1$ 인 일차결합이고 $c = \sqrt{1/S_{xx}}$ 다. 보조정리가 요구하는 두 가지 — $SSE/\sigma^2$ 이 $\chi^2_{n-2}$ 이고 $\hat\beta_1$ 과 독립이라는 것 — 이 거기서 증명되어 있으므로

    $$
    \frac{\hat{\beta}_1 - \beta_1}{s\sqrt{\dfrac{1}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim t_{n-2} \qquad \square
    $$

### 구성 요소

정리의 식을 이루는 각 조각이 무엇을 재는지 따로 본다.

**추정된 기울기** $\hat{\beta}_1$: 기울기의 OLS 추정값으로, 적합된 직선에서 $x$가 한 단위 클 때 적합값 $\hat y$ 이 달라지는 양이다.

**참 기울기** $\beta_1$: 우리가 추정하려는 미지의 모수. 가설검정은 보통 $\beta_1 = 0$인지를 살핀다.

**잔차 표준편차** $s$: $x$와의 선형관계로 설명되지 않는 $y$의 변동을 잰다.

$$
s = \sqrt{\frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{n - 2}}
$$

여기서 $\hat{y}_i$는 적합값이고, $n - 2$는 $\beta_0$과 $\beta_1$ 둘 다 추정한 것을 반영한다.

**$x$의 제곱합**: $S_{xx} = \sum_{i=1}^n (x_i - \bar{x})^2$은 설명변수 값들의 산포를 담으며 기울기 추정의 정밀도를 곧바로 결정한다.

**기울기의 표준오차**: 분모 $s \sqrt{1 / S_{xx}}$는 표집변동으로 인한 $\hat{\beta}_1$의 불확실성을 수량화하며, 잔차의 산포와 설명변수의 산포를 결합한다.

---

## 3. 주어진 점에서의 반응의 기댓값

<div class="thmbox" markdown>

### 정리 2. 평균반응 추정량의 t 분포 { .thm }

같은 모형에서 임의로 고정한 $x_0$에 대해

$$
\frac{(\hat{\beta}_0 + \hat{\beta}_1 x_0) - (\beta_0 + \beta_1 x_0)}{s\sqrt{\dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim t_{n-2}
$$

이다.

</div>

??? proof "증명"


    **1단계: 무엇의 분포를 묻는가.** $x_0$ 에서의 평균반응은 $\theta = \beta_0 + \beta_1 x_0$ 이고 그 추정량은 $\hat\theta = \hat\beta_0 + \hat\beta_1 x_0$ 다. 두 추정량이 같은 자료에서 나와 서로 얽혀 있으므로 $\operatorname{Var}(\hat\theta)$ 를 둘의 분산만으로 적을 수 없다. **얽힘을 피해 가는 길이 있다.**

    **2단계: 중심에서 다시 적는다.** 정규방정식(normal equations)이 주는 $\hat\beta_0 = \bar y - \hat\beta_1\bar x$ 를(앞 쪽 [최소제곱 추정](least_squares.md)) 넣으면 추정량이 두 조각으로 갈린다.

    $$
    \hat\theta := \hat\beta_0 + \hat\beta_1 x_0
    = \bar y - \hat\beta_1\bar x + \hat\beta_1 x_0
    = \underbrace{\bar y}_{\text{중심의 높이}} + \underbrace{\hat\beta_1(x_0 - \bar x)}_{\text{중심에서 기울여 간 몫}}
    $$

    **직선은 언제나 $(\bar x,\ \bar y)$ 를 지난다**는 사실을 적은 것이고, 이 꼴에서 나머지가 전부 따라 나온다.

    **3단계: 두 조각이 상관되지 않는다.** 이것이 이 증명의 핵심이다. 정리 1 의 $3$ 단계에서 $\hat\beta_1 = \sum_j c_j y_j$ 이고 $\sum_j c_j = 0$ 이었다. $y_i$ 들이 서로 독립이고 분산이 모두 $\sigma^2$ 이므로

    $$
    \operatorname{Cov}(\bar y,\ \hat\beta_1)
    = \operatorname{Cov}\!\Bigl(\frac1n\sum_i y_i,\ \sum_j c_j y_j\Bigr)
    = \frac1n\sum_i\sum_j c_j \operatorname{Cov}(y_i, y_j)
    = \frac{\sigma^2}{n}\underbrace{\sum_j c_j}_{0}
    = 0
    $$

    이다. **가중치의 합이 $0$ 이라는 한 줄이 두 조각을 떼어 놓는다.**

    **4단계: 평균과 분산.** $E[\bar y] = \beta_0 + \beta_1\bar x$ 이고 정리 1 에서 $E[\hat\beta_1] = \beta_1$ 이므로

    $$
    E[\hat\theta] = (\beta_0 + \beta_1\bar x) + \beta_1(x_0 - \bar x) = \beta_0 + \beta_1 x_0
    $$

    으로 불편이다. 분산은 $3$ 단계 덕분에 **교차항 없이** 더해진다.

    $$
    \operatorname{Var}(\hat\theta)
    = \operatorname{Var}(\bar y) + (x_0-\bar x)^2\operatorname{Var}(\hat\beta_1)
    = \frac{\sigma^2}{n} + (x_0-\bar x)^2\frac{\sigma^2}{S_{xx}}
    = \sigma^2\!\left(\frac{1}{n} + \frac{(x_0-\bar x)^2}{S_{xx}}\right)
    $$

    **식의 모양이 여기서 설명된다.** 두 항은 서로 다른 두 가지의 변동이다 — 앞은 **중심 높이**를 얼마나 잘 아는가($1/n$ 로 줄어든다), 뒤는 **기울기**를 얼마나 잘 아는가에 $x_0$ 가 중심에서 떨어진 거리의 제곱을 곱한 것이다. 그래서 **$x_0 = \bar x$ 에서 가장 좁고** 멀어질수록 이차식으로 벌어진다. [신뢰대와 예측대](prediction_bands.md)에서 그리는 나비넥타이가 그 모양이다.

    !!! note "흔히 적는 세 공식도 여기서 나온다"
        첫째 $\operatorname{Var}(\hat\beta_1) = \sigma^2/S_{xx}$ 는 정리 1 에서 얻었다. 나머지 둘은 위의 분산식에서 나온다. $x_0 = 0$ 을 넣으면 $\hat\theta = \hat\beta_0$ 이므로

        $$
        \operatorname{Var}(\hat\beta_0) = \sigma^2\!\left(\frac1n + \frac{\bar x^2}{S_{xx}}\right)
        $$

        이고, $\hat\beta_0 = \bar y - \bar x\hat\beta_1$ 과 $3$ 단계를 쓰면

        $$
        \operatorname{Cov}(\hat\beta_0,\ \hat\beta_1)
        = \operatorname{Cov}(\bar y,\ \hat\beta_1) - \bar x\operatorname{Var}(\hat\beta_1)
        = -\,\frac{\bar x\,\sigma^2}{S_{xx}}
        $$

        이다. **$\bar x$ 가 분자에 혼자 앉아 있는** 그 식이고, 아래 상자가 그것을 그림으로 따라간다. 세 공식을 외워서 쓰는 대신 중심화한 꼴 하나에서 꺼내 쓰는 편이 낫다.

    **5단계: 표준화.** $\sigma$ 를 알면

    $$
    \frac{(\hat{\beta}_0 + \hat{\beta}_1 x_0) - (\beta_0 + \beta_1 x_0)}{\sigma\sqrt{\dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}}} \sim N(0, 1)
    $$

    **6단계: $\sigma$ 대신 $s$.** $\hat\theta$ 는 두 추정량의 일차결합이므로($a=1$, $b=x_0$) 보조정리 1 이 그대로 적용된다. $c = \sqrt{1/n + (x_0-\bar x)^2/S_{xx}}$ 로 두면

    $$
    \frac{(\hat{\beta}_0 + \hat{\beta}_1 x_0) - (\beta_0 + \beta_1 x_0)}{s\sqrt{\dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}}} \sim t_{n-2} \qquad \square
    $$

### 구성 요소

분모가 왜 저 모양인지 조각별로 본다.

**예측된 평균반응** $\hat{\beta}_0 + \hat{\beta}_1 x_0$: 적합된 회귀직선에서 $x = x_0$일 때 $y$의 추정된 기댓값.

**참 평균반응** $\beta_0 + \beta_1 x_0$: $x = x_0$일 때 $y$의 미지의 모평균.

**평균 예측의 표준오차**: 분모는 두 개의 분산 성분으로 이루어진다.

- $\dfrac{1}{n}$: 직선의 중심 높이 $\bar y$ 를 추정하는 데서 오는 변동.
- $\dfrac{(x_0 - \bar{x})^2}{\sum_{i=1}^n(x_i - \bar{x})^2}$: 기울기를 추정하는 데서 오는 변동으로, $x_0$이 $\bar{x}$에서 멀수록 커진다.

따라서 평균반응의 신뢰대는 $\bar{x}$에서 가장 좁고 $x_0$이 자료의 중심에서 멀어질수록 넓어진다.

### 절편은 x₀ = 0 에서의 평균반응이다

절편 $\beta_0$ 은 $x = 0$ 에서의 평균반응 $\beta_0 + \beta_1 \cdot 0$ 이다. 그러므로 절편 추정량의 표집분포는 정리 2 에 $x_0 = 0$ 을 넣으면 나온다. 아래 증명은 그 대입에 기대지 않고 절편만 놓고 직접 유도하는 길을 적는다.

<div class="thmbox" markdown>

### 따름정리 1. 절편 추정량의 t 분포 { .thm }

정규오차 단순선형회귀 모형 아래에서

$$
\frac{\hat{\beta}_0 - \beta_0}{s\sqrt{\dfrac{1}{n} + \dfrac{\bar{x}^2}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim t_{n-2}
$$

이다.

</div>

??? proof "증명"

    정리 2 에 $x_0 = 0$ 을 넣으면 끝나지만, 절편만 놓고 처음부터 따라가도 네 걸음이다.

    **1단계: 절편을 두 조각으로 적는다.** 정규방정식이 주는 관계(앞 쪽 [최소제곱 추정](least_squares.md))

    $$
    \hat\beta_0 = \bar y - \bar x\,\hat\beta_1
    $$

    에서 $\bar y$ 와 $\hat\beta_1$ 은 둘 다 $y_1, \ldots, y_n$ 의 일차결합이다. 그러므로 $\hat\beta_0$ 도 독립인 정규 확률변수들의 일차결합이고 **정규분포**를 따른다. 남은 일은 평균과 분산을 구하는 것이다.

    **2단계: 평균.** $E[\bar y] = \beta_0 + \beta_1\bar x$ 이고 정리 1 에서 $E[\hat\beta_1] = \beta_1$ 이므로

    $$
    E[\hat\beta_0] = (\beta_0 + \beta_1\bar x) - \bar x\,\beta_1 = \beta_0
    $$

    이다. 절편 추정량은 불편이다.

    **3단계: 분산.** 정리 2 의 증명 3단계에서 보았듯 $\operatorname{Cov}(\bar y,\ \hat\beta_1) = 0$ 이다. 두 조각이 상관이 없으니 분산이 그대로 더해진다.

    $$
    \operatorname{Var}(\hat\beta_0)
    = \operatorname{Var}(\bar y) + \bar x^2\operatorname{Var}(\hat\beta_1)
    = \frac{\sigma^2}{n} + \bar x^2\,\frac{\sigma^2}{S_{xx}}
    = \sigma^2\!\left(\frac{1}{n} + \frac{\bar x^2}{S_{xx}}\right)
    $$

    앞 항은 **중심 높이** $\bar y$ 를 모르는 몫이고, 뒤 항은 **기울기**를 모르는 몫에 중심에서 $x = 0$ 까지의 거리 $\bar x$ 의 제곱이 곱해진 것이다. 그러므로

    $$
    \hat\beta_0 \sim N\!\left(\beta_0,\ \sigma^2\!\left(\frac{1}{n} + \frac{\bar x^2}{S_{xx}}\right)\right),
    \qquad
    \frac{\hat\beta_0 - \beta_0}{\sigma\sqrt{\dfrac{1}{n} + \dfrac{\bar x^2}{S_{xx}}}} \sim N(0, 1)
    $$

    이다.

    **4단계: $\sigma$ 대신 $s$.** $\hat\beta_0$ 은 두 추정량의 일차결합 $a\hat\beta_0 + b\hat\beta_1$ 에서 $a = 1$, $b = 0$ 인 경우이므로 보조정리 1 이 그대로 적용된다. $c = \sqrt{1/n + \bar x^2/S_{xx}}$ 로 두면

    $$
    \frac{\hat{\beta}_0 - \beta_0}{s\sqrt{\dfrac{1}{n} + \dfrac{\bar{x}^2}{S_{xx}}}} \sim t_{n-2} \qquad \square
    $$

    **정리 2 와 맞대면** 같은 식이다. 정리 2 의 분산 $\sigma^2\bigl(1/n + (x_0 - \bar x)^2/S_{xx}\bigr)$ 에 $x_0 = 0$ 을 넣으면 $(x_0 - \bar x)^2 = \bar x^2$ 이 되어 위 3단계의 값이 나온다.

이 장은 절편을 $\beta_0$, 기울기를 $\beta_1$ 로만 적는다. 모형을 $y = \alpha + \beta x + \varepsilon$ 로 적는 책과 강의에서는(경제·금융 쪽에 흔하다 — [단순선형회귀](../linear_regression/simple.md)가 그 관습을 적어 둔다) 같은 결과를 $\hat\alpha$ 와 $\hat\beta$ 로 적는다. 이 책의 $\hat\beta_0$ 이 그 $\hat\alpha$ 이고 $\hat\beta_1$ 이 그 $\hat\beta$ 다.

표준오차를 읽는 법은 셋이다.

- **$\bar x = 0$ 이면 $s/\sqrt n$ 이다.** 그때 $\hat\beta_0 = \bar y$ 이고, 절편의 추론은 평균 하나의 $t$ 추론과 같은 꼴이 된다(자유도만 $n-2$ 다).
- **$\bar x$ 가 $0$ 에서 멀수록 커진다.** $x = 0$ 이 자료의 중심에서 멀다는 뜻이고, 절편은 그 먼 자리까지 직선을 끌고 가서 읽은 높이이기 때문이다. 기울기의 표준오차 $s/\sqrt{S_{xx}}$ 에는 $\bar x$ 가 없다는 것과 견주어 볼 만하다 — 아래 상자의 표가 그 차이를 수로 보인다.
- **$x = 0$ 이 관측 범위 밖이면 절편의 추론은 외삽이다.** 식은 그대로 서지만 「직선이 $x = 0$ 까지 맞다」는 가정 위의 수다. 그런 자료에서 $H_0\colon \beta_0 = 0$ 의 검정은 대개 물을 까닭이 없는 물음이다.

`statsmodels` 요약표의 `const`(또는 `Intercept`) 행에 찍히는 `std err`·`t`·`P>|t|` 가 이 따름정리의 표준오차와, $H_0\colon \beta_0 = 0$ 에 대한 $t$ 통계량과 $p$ 값이다.

---

## 4. 주어진 점에서의 반응(예측)

<div class="thmbox" markdown>

### 정리 3. 개별 반응 예측오차의 t 분포 { .thm }

같은 모형에서 $x_0$ 에서 **새로** 관측할 값 $y_0 = \beta_0 + \beta_1 x_0 + \varepsilon$ 을 생각하자. 여기서 $\varepsilon \sim N(0,\sigma^2)$ 은 자료를 만든 $\varepsilon_1,\ldots,\varepsilon_n$ 과 **독립**이다. 그러면

$$
\frac{(\hat{\beta}_0 + \hat{\beta}_1 x_0) - (\beta_0 + \beta_1 x_0 + \varepsilon)}{s\sqrt{1 + \dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{\sum_{i=1}^n(x_i - \bar{x})^2}}} \sim t_{n-2}
$$

이다.

</div>

??? proof "증명"


    **1단계: 예측오차를 두 토막으로 가른다.** $\hat\theta = \hat\beta_0 + \hat\beta_1 x_0$ 와 $\theta = \beta_0 + \beta_1 x_0$ 라 쓰면 $y_0 = \theta + \varepsilon$ 이므로

    $$
    \hat y_0 - y_0 = \hat\theta - y_0
    = \underbrace{(\hat\theta - \theta)}_{\text{직선을 어디에 그었나}} \;-\; \underbrace{\varepsilon}_{\text{새 관측이 어디에 떨어지나}}
    $$

    다. **정리 2 가 앞 토막을 이미 다 재어 두었다** — 평균이 $0$ 이고 분산이 $\sigma^2(1/n + (x_0-\bar x)^2/S_{xx})$ 다. 남은 일은 뒤 토막을 붙이는 것뿐이다.

    **2단계: 두 토막이 독립이다 — 그리고 이것은 가정이다.** $\hat\theta$ 는 $y_1,\ldots,y_n$ 만으로 만들어지므로 $\varepsilon_1,\ldots,\varepsilon_n$ 의 함수이고, $\varepsilon$ 은 정리의 가정에서 그 $n$ 개와 독립이라고 **둔 것**이다. 유도된 사실이 아니라 **모형이 그렇게 약속한 것**이므로, 새 관측이 자료와 같은 기제에서 나오지 않으면 이 정리는 쓸 수 없다.

    **3단계: 평균과 분산.** 정리 2 에서 $E[\hat\theta] = \theta$ 이고 $E[\varepsilon] = 0$ 이므로 $E[\hat y_0 - y_0] = 0$ 이다. $2$ 단계 덕분에 분산은 **교차항 없이** 더해진다.

    $$
    \operatorname{Var}(\hat y_0 - y_0)
    = \operatorname{Var}(\hat\theta) + \operatorname{Var}(\varepsilon)
    = \underbrace{\sigma^2\!\left(\frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}}\right)}_{\text{추정의 불확실성}} + \underbrace{\sigma^2}_{\text{줄일 수 없는 잡음}}
    = \sigma^2\!\left(1 + \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}}\right)
    $$

    **근호 안의 $1$ 이 어디서 왔는지가 이 정리의 전부다.** 앞 두 항은 $n$ 이 커지면 $0$ 으로 가지만 $1$ 은 남는다. 자료를 아무리 모아도 **다음 한 건이 어디에 떨어질지는 $\sigma$ 만큼 모른다** — 그것이 줄어들지 않는 까닭은 추정이 부정확해서가 아니라 세상이 그만큼 흔들리기 때문이다. 들머리의 $5.10$ 배가 이 $1$ 하나에서 나온 수다.

    **4단계: 정규성.** $\hat\theta$ 는 독립인 정규확률변수 $y_1,\ldots,y_n$ 의 일차결합이므로 정규이고, $\varepsilon$ 도 정규이며 둘이 독립이다. 독립인 두 정규의 차는 다시 정규이므로 $\hat y_0 - y_0$ 이 정규다.

    **5단계: $\sigma$ 를 알 때의 표준화.** 평균 $0$, 분산을 위에서 얻었으므로

    $$
    \frac{\hat{y}_0 - y_0}{\sigma\sqrt{1 + \dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}}} \sim N(0, 1)
    $$

    **6단계: $\sigma$ 대신 $s$.** 보조정리 1 의 마지막 문장이 덮는 경우다. $SSE$ 는 $\varepsilon_1,\ldots,\varepsilon_n$ 만의 함수이므로 $\varepsilon$ 과도 독립이고, 따라서 분자 전체가 $SSE$ 와 독립이다. $c = \sqrt{1 + 1/n + (x_0-\bar x)^2/S_{xx}}$ 로 두면

    $$
    \frac{(\hat{\beta}_0 + \hat{\beta}_1 x_0) - (\beta_0 + \beta_1 x_0 + \varepsilon)}{s\sqrt{1 + \dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}}} \sim t_{n-2} \qquad \square
    $$

### 구성 요소

분모가 앞의 것과 어디서 달라지는지 조각별로 본다.

**예측된 반응** $\hat{y}_0 = \hat{\beta}_0 + \hat{\beta}_1 x_0$: $x_0$에서의 점 예측값.

**참 개별반응** $y_0 = \beta_0 + \beta_1 x_0 + \varepsilon$: 실제 관측값으로, 무작위 오차 $\varepsilon \sim N(0, \sigma^2)$만큼 평균반응과 다르다.

**개별 예측의 표준오차**: 분모는 세 개의 분산 성분을 포함한다.

- $1$: 새 관측값의 오차 $\varepsilon$ 이 참 회귀직선 주위에서 갖는 변동, 곧 오차분산 $\sigma^2$ 의 몫.
- $\dfrac{1}{n}$: 회귀계수(regression coefficient)를 추정하는 데서 오는 표집변동 가운데 직선의 중심 높이 $\bar y$ 의 몫.
- $\dfrac{(x_0 - \bar{x})^2}{S_{xx}}$: 같은 표집변동 가운데 기울기의 몫. $x_0$ 가 $\bar{x}$에서 멀어질수록 커진다.

앞머리의 $1$이 평균반응의 경우와 결정적으로 다른 점이다. 이 항 때문에 개별 관측값에 대한 예측구간(prediction interval)은 언제나 평균반응에 대한 신뢰구간보다 넓다.

---

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 절편과 기울기는 따로 흔들리지 않는다

정리 2 의 증명이 그 얽힘을 **피해** 갔다 — 중심에서 다시 적어 상관되지 않는 두 조각으로 갈랐다. 그러니 얽힘 자체는 쪽지에 적힌 식 하나로 남았는데, 그 식을 들여다보면 할 말이 더 있다.

$$
\operatorname{Cov}(\hat\beta_0, \hat\beta_1) = -\,\frac{\bar x\,\sigma^2}{S_{xx}},
\qquad
\operatorname{Corr}(\hat\beta_0, \hat\beta_1) = \frac{-\bar x}{\sqrt{S_{xx}/n + \bar x^2}}
$$

**$\bar x$ 가 분자에 혼자 앉아 있다.** 자료의 모양을 하나도 바꾸지 않고 $x$ 를 통째로 옮기기만 해도 두 추정량의 관계가 달라진다는 뜻이다.

![x 의 평균을 옮기면 절편과 기울기의 결합분포가 어떻게 기울어지는지, 그리고 상관이 식대로 -1 에 다가가는 모습](./img/intercept_slope_corr.png)

$n = 25$, $\sigma = 2$, 참값 $(\beta_0, \beta_1) = (2,\ 1.5)$ 로 $2$ 만 번씩 반복했다. $x$ 의 산포는 모든 경우에 똑같이 두고 평균만 옮겼다.

| $\bar x$ | 모의실험의 상관 | 식 | $\mathrm{SD}(\hat\beta_0)$ | $\mathrm{SD}(\hat\beta_1)$ |
|---|---|---|---|---|
| $0$ | $+0.010$ | $0.000$ | $0.398$ | $0.133$ |
| $2$ | $-0.552$ | $-0.554$ | $0.481$ | $0.133$ |
| $5$ | $-0.857$ | $-0.857$ | $0.783$ | $0.134$ |
| $50$ | $-0.998$ | $-0.998$ | $6.679$ | $0.133$ |

왼쪽 판의 두 구름이 그 수를 그림으로 옮긴 것이다. 청록 구름($\bar x = 0$)은 둥글고, 붉은 구름($\bar x = 5$)은 왼쪽 위에서 오른쪽 아래로 길게 기울어 있다. **기울었다는 것은 이런 뜻이다** — 어떤 표본에서 기울기를 크게 추정하면 그 표본에서는 절편이 대개 작게 나온다. 직선이 자료 뭉치를 지나가야 하는데 $x$ 가 $0$ 에서 멀리 있으면, 그 뭉치를 지렛대 삼아 직선이 **시소처럼** 움직이기 때문이다.

표의 마지막 두 열이 중요하다. $\bar x$ 를 $0$ 에서 $50$ 으로 옮기는 동안 **$\mathrm{SD}(\hat\beta_0)$ 은 $0.398$ 에서 $6.679$ 로 $17$ 배가 되는데 $\mathrm{SD}(\hat\beta_1)$ 은 $0.133$ 에서 꿈쩍도 하지 않는다.** 기울기는 중심을 어디에 두든 같은 정밀도로 추정된다 — $S_{xx}$ 가 평행이동에 변하지 않기 때문이다. 흔들리는 것은 절편뿐이고, 절편이 가리키는 「$x = 0$ 일 때의 $y$」 가 자료에서 멀어질수록 그 값은 외삽이 된다.

실무로 옮기면 셋이다. 첫째, **중심화한 $x$ 를 쓰면 절편이 「$\bar x$ 에서의 평균반응」이 되고** 그 표준오차가 가장 작아진다. 둘째, 교호작용(interaction)이나 다항 항을 넣을 때 중심화를 권하는 까닭도 같다 — $\bar x$ 가 $0$ 에서 멀면 곱항의 열과 원래 항의 열이 거의 같은 방향을 가리켜, 두 계수 추정량 사이에 같은 꼴의 강한 상관이 생긴다. 셋째, 이 상관은 **신뢰대의 모양**으로도 나타난다. 위 $3$ 절의 신뢰대가 나비넥타이 모양으로 $\bar x$ 에서 가장 좁은 것이 바로 두 추정량이 거기서 서로를 상쇄하기 때문이다.

!!! note "같은 중심화, 다른 증상"
    12.11절 [statsmodels 최소제곱 인터페이스](../package_usage/statsmodels.md)의 상자에서는 중심화하지 않은 $x$ 가 **조건수 경고**를 켰다. 여기서는 같은 일이 **절편과 기울기의 상관**으로 나타난다. 둘은 같은 사실의 두 얼굴이다 — 상수 열과 $x$ 열이 거의 같은 방향을 가리킨다는 것.

_확인한 곳 — 표와 그림의 수는 모두 직접 모의실험해 얻은 값이고, 식과 나란히 놓아 몬테카를로 오차 안에서 맞는 것을 확인했다(상관의 차이가 가장 큰 행이 $\bar x = 0$ 의 $0.010$ 이다)_

</div>

---

## 5. 요약 비교

| 대상 | 표준오차 | 분포 |
|:---|:---|:---|
| 기울기 $\hat{\beta}_1$ | $s\sqrt{\dfrac{1}{S_{xx}}}$ | $t_{n-2}$ |
| 절편 $\hat{\beta}_0$ ($x_0 = 0$ 에서의 평균반응) | $s\sqrt{\dfrac{1}{n} + \dfrac{\bar{x}^2}{S_{xx}}}$ | $t_{n-2}$ |
| $x_0$에서의 평균반응 | $s\sqrt{\dfrac{1}{n} + \dfrac{(x_0-\bar{x})^2}{S_{xx}}}$ | $t_{n-2}$ |
| $x_0$에서의 개별반응 | $s\sqrt{1 + \dfrac{1}{n} + \dfrac{(x_0-\bar{x})^2}{S_{xx}}}$ | $t_{n-2}$ |

통계량은 모두 같은 $t_{n-2}$ 분포를 따르지만 표준오차가 다르다(절편은 평균반응의 한 경우다). 기울기에서 평균반응, 개별반응으로 갈수록 근호 안에 들어오는 불확실성의 원천이 늘어난다.

![예측오차의 분산을 이루는 세 조각과 그에 따른 표준오차](./img/three_variance_pieces.png)

왼쪽 그림은 표의 마지막 행에 있는 제곱근 안의 세 항을 $x_0$의 함수로 쌓아 올린 것이다. $n = 25$, $x$가 $0$부터 $10$까지 고르게 퍼져 있어 $\bar{x} = 5$, $S_{xx} = 225.7$이고 $\sigma = 1$로 두었다. 맨 아래 파란 영역은 $1/n = 0.04$로 $x_0$에 상관없이 일정하다. 회귀직선의 **높이**를 표본으로 추정한 데서 오는 몫이다. 그 위 초록 영역이 $(x_0 - \bar{x})^2/S_{xx}$로, $x_0 = \bar{x}$에서 정확히 0이고 바깥으로 갈수록 이차함수로 벌어진다. **기울기**를 추정한 데서 오는 몫이며, 지렛대가 길수록 기울기의 작은 오차가 큰 높이 오차로 증폭되는 것이 이 항이다. 맨 위 주황 영역은 값이 언제나 $1$인 줄일 수 없는 잡음이다.

세 통계량이 갈리는 지점이 여기다. 기울기 검정은 초록 조각에서 지렛대 $(x_0 - \bar{x})^2$ 을 뗀 $1/S_{xx}$ 만 쓰고, 평균반응의 신뢰구간은 파랑과 초록을 쓰며, 개별반응의 예측구간은 셋을 다 쓴다. 그 차이가 얼마나 큰지 오른쪽에서 볼 수 있다. $x_0 = \bar{x}$에서 평균반응의 표준오차는 $\sigma/\sqrt{25} = 0.200$인 반면 개별반응은 $\sigma\sqrt{1 + 1/25} = 1.020$으로 **5.10배**다. 근호 안에 $1$을 더하는 것이 이만한 차이를 만든다.

반대로 자료 범위를 벗어나면 이야기가 달라진다. $x_0 = 12$(관측 범위의 오른쪽 끝에서 2만큼 밖)에서 기울기 조각은 $0.217$까지 커져 평균반응의 표준오차가 $0.507$로 $\bar{x}$에서의 두 배 반이 된다. 같은 자리에서 개별반응의 표준오차는 $1.121$로 거의 그대로다. 두 표준오차의 비는 $5.10$배에서 $2.21$배로 줄어든다. 곧 **외삽은 신뢰대를 빠르게 망가뜨리지만 예측대는 상대적으로 덜 흔든다.** 예측대는 원래부터 줄일 수 없는 잡음이 지배하고 있었기 때문이다. 회색으로 칠한 구간이 자료가 실제로 있는 범위이며, 그 바깥의 곡선들은 "모형이 계속 맞다면"이라는 가정 위에서만 뜻을 갖는다는 점도 잊지 말아야 한다.

---

## 6. 기울기의 검정을 분산분석으로 다시 읽기

정리 1 의 $t$ 검정은 「기울기가 $0$ 인가」를 물었다. 같은 물음을 **변동을 가르는 말**로 적을 수 있고, 그렇게 적은 것이 회귀 출력 위쪽의 `F-statistic` 과 `Prob (F-statistic)` 이다. 10장의 분산분석(analysis of variance, [ANOVA](../../glossary.md#anova))이 집단평균으로 하던 일을 여기서는 직선이 한다.

### 변동을 둘로 가른다

기울기가 $0$ 이면 모형은 $y_i = \beta_0 + \varepsilon_i$ 가 된다. 모든 관측값이 **하나의 공통 평균**을 갖는다는 말이다. 그 평균 $\beta_0$ 은 모르는 값이고 $\bar y$ 로 추정한다. 이 모형이 남기는 변동이 총제곱합(total sum of squares, [SST](../../glossary.md#sst))이고, 직선을 넣으면 그것이 둘로 갈린다.

$$
\underbrace{\sum_{i=1}^n (y_i - \bar y)^2}_{SST}
= \underbrace{\sum_{i=1}^n (\hat y_i - \bar y)^2}_{SSR}
+ \underbrace{\sum_{i=1}^n (y_i - \hat y_i)^2}_{SSE}
$$

$SSR$ 은 회귀제곱합(regression sum of squares)으로 직선이 설명한 변동이고, $SSE$ 는 오차제곱합(error sum of squares)으로 보조정리 1 의 그 $SSE$ 다. 교차항이 사라지는 것은 잔차가 적합값과 직교하기 때문이다(보조정리 1 의 증명에서 잔차벡터가 $\mathbf 1$ 과 $\mathbf x$ 에 모두 직교했다). 적합값은 $\hat y_i = \bar y + \hat\beta_1(x_i - \bar x)$ 이므로 설명한 변동은 기울기 하나로 적힌다.

$$
SSR = \sum_{i=1}^n \hat\beta_1^2 (x_i - \bar x)^2 = \hat\beta_1^2 S_{xx}
$$

<div class="thmbox" markdown>

### 정리 4. 기울기의 F 통계량 { .thm }

정규오차 단순선형회귀 모형에서 $H_0: \beta_1 = 0$ 이 참이면

$$
F = \frac{SSR/1}{SSE/(n-2)} \sim F_{1,\,n-2}
$$

이다. 이 $F$ 는 정리 1 의 통계량에 $\beta_1 = 0$ 을 넣은 $t = \hat\beta_1 \big/ \bigl(s/\sqrt{S_{xx}}\bigr)$ 의 제곱이고($F = t^2$), 두 검정의 $p$ 값은 같은 수다.

</div>

??? proof "증명"

    **1단계: $F = t^2$.** $s^2 = SSE/(n-2)$ 이고 $SSR = \hat\beta_1^2 S_{xx}$ 이므로

    $$
    t^2 = \frac{\hat\beta_1^2 S_{xx}}{s^2} = \frac{SSR}{SSE/(n-2)} = F
    $$

    이다.

    **2단계: 분자의 분포.** 정리 1 의 증명에서 $\hat\beta_1 \sim N(\beta_1,\ \sigma^2/S_{xx})$ 였다. $H_0$ 아래에서는 $\hat\beta_1\sqrt{S_{xx}}/\sigma \sim N(0, 1)$ 이므로 그 제곱인

    $$
    \frac{SSR}{\sigma^2} = \frac{\hat\beta_1^2 S_{xx}}{\sigma^2} \sim \chi^2_1
    $$

    이다.

    **3단계: 분모의 분포와 독립성.** 보조정리 1 이 $SSE/\sigma^2 \sim \chi^2_{n-2}$ 이고 $SSE$ 가 $\hat\beta_1$ 과 독립임을 준다. $SSR$ 은 $\hat\beta_1$ 의 함수이므로 $SSR$ 과 $SSE$ 도 독립이다.

    **4단계: 비.** 서로 독립인 두 카이제곱을 각각 자유도로 나눈 비가 [F 분포](../../ch04/continuous_distributions/f_distribution.md)의 정의이므로

    $$
    F = \frac{(SSR/\sigma^2)/1}{(SSE/\sigma^2)/(n-2)} \sim F_{1,\,n-2}
    $$

    이다. 모르는 $\sigma^2$ 이 약분되어 사라진다.

    **5단계: 두 $p$ 값.** $T \sim t_{n-2}$ 이면 $T^2 \sim F_{1,\,n-2}$ 이다. 따라서 관측값 $t$ 에 대해

    $$
    P\bigl(F_{1,\,n-2} \ge t^2\bigr) = P\bigl(\lvert T \rvert \ge \lvert t \rvert\bigr)
    $$

    이고, 왼쪽이 $F$ 검정의 $p$ 값, 오른쪽이 양측 $t$ 검정의 $p$ 값이다. $\square$

### 분산분석표

세 제곱합과 자유도를 표로 모은 것이 회귀의 분산분석표다.

| 요인 | 제곱합 | 자유도 | 평균제곱 | $F$ |
|:---|:---|:---|:---|:---|
| 회귀 | $SSR$ | $1$ | $MSR = SSR/1$ | $MSR/MSE$ |
| 오차 | $SSE$ | $n-2$ | $MSE = SSE/(n-2) = s^2$ | |
| 전체 | $SST$ | $n-1$ | | |

전체의 자유도가 $n$ 이 아니라 $n - 1$ 인 것은 공통 평균을 $\bar y$ 로 추정하느라 하나를 썼기 때문이다. 남은 $n - 1$ 이 기울기 몫 $1$ 과 잔차 몫 $n - 2$ 로 갈린다.

10.1절 [F 검정 절차](../../ch10/anova_one_way/f_test.md)의 일원배치 분산분석(one-way analysis of variance) 표와 나란히 놓으면 같은 표다. 두 검정은 귀무가설(null hypothesis)이 같다. 어느 쪽이든 「모든 관측값의 평균이 하나다」이고, 그 하나를 $\bar y$ 로 추정한다. 다른 것은 평균이 하나가 아닐 때 그것을 무엇으로 설명하는가뿐이다.

| | 일원배치 분산분석 | 단순선형회귀 |
|:---|:---|:---|
| 귀무가설 | 집단평균이 모두 같다 | 기울기가 $0$ 이다 |
| 평균을 설명하는 것 | 집단평균 $k$ 개 | 직선 하나 |
| 설명한 변동 | $SSB$, 자유도 $k - 1$ | $SSR$, 자유도 $1$ |
| 남은 변동 | $SSW$, 자유도 $N - k$ | $SSE$, 자유도 $n - 2$ |
| 통계량 | $MSB/MSW$ | $MSR/MSE$ |

10장의 $SST = SSB + SSW$ 와 여기의 $SST = SSR + SSE$ 는 같은 분해다. 설명변수가 여럿인 경우와, 집단을 설명변수로 넣으면 두 $F$ 가 같은 수가 된다는 것은 다음 쪽 [일반 OLS 추정량의 표집분포](sampling_dist_general.md) $6$ 절에서 본다.

!!! note "공통 평균을 이미 안다면 다른 검정이 된다"
    귀무가설이 「평균이 **알려진 값** $\mu_0$ 이다」라면 기준이 되는 변동은 $\sum_i (y_i - \mu_0)^2$ 이고 자유도는 $n$ 이다. 추정한 것이 없으니 잃는 자유도도 없다. 이 변동은

    $$
    \sum_{i=1}^n (y_i - \mu_0)^2 = n(\bar y - \mu_0)^2 + SSR + SSE
    $$

    로 셋으로 갈리고, 앞의 둘을 합쳐 $\bigl(n(\bar y - \mu_0)^2 + SSR\bigr)/2$ 를 $MSE$ 로 나눈 것이 $F_{2,\,n-2}$ 를 따른다. 그것은 「절편이 $\mu_0$ 이고 기울기가 $0$ 이다」를 **함께** 검정하는 다른 검정이다. 회귀 출력의 `F-statistic` 은 이것이 아니다. 출력의 $F$ 는 공통 평균이 얼마인지는 묻지 않고 $\bar y$ 로 추정해 둔 채, 평균이 $x$ 에 따라 달라지는지만 묻는다.

### 출력에서 읽는 법

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> F 검정과 t 검정이 같은 검정인지 수로 확인하기. 열 사람의 공부 시간 $x$ 와 시험 점수 $y$ 로 직선을 적합한다.

**(1)** $SST = SSR + SSE$ 와 $SSR = \hat\beta_1^2 S_{xx}$ 를 확인하시오.

**(2)** $F$ 와 $t^2$ 이 같은지, 두 $p$ 값이 같은지 확인하시오.

**(3)** `statsmodels` 의 `F-statistic` 과 `Prob (F-statistic)` 이 무엇과 같은지 밝히시오.

</div>

??? success "풀이"
    ```python
    import numpy as np
    from scipy import stats
    import statsmodels.api as sm

    # 공부 시간(시간)과 시험 점수
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    y = np.array([52, 55, 61, 60, 68, 70, 69, 77, 80, 83], dtype=float)
    n = len(y)

    # 최소제곱 적합
    Sxx = np.sum((x - x.mean())**2)
    b1 = np.sum((x - x.mean()) * (y - y.mean())) / Sxx
    b0 = y.mean() - b1 * x.mean()
    fitted = b0 + b1 * x

    # 변동의 분해
    SST = np.sum((y - y.mean())**2)
    SSR = np.sum((fitted - y.mean())**2)
    SSE = np.sum((y - fitted)**2)
    MSE = SSE / (n - 2)

    # 두 통계량과 두 p 값
    F = (SSR / 1) / MSE
    t = b1 / np.sqrt(MSE / Sxx)
    p_F = stats.f.sf(F, 1, n - 2)
    p_t = 2 * stats.t.sf(abs(t), n - 2)

    print(f"SST = {SST:.4f}, SSR = {SSR:.4f}, SSE = {SSE:.4f}, SSR + SSE = {SSR + SSE:.4f}")
    print(f"SSR = b1^2 * Sxx = {b1**2 * Sxx:.4f}")
    print(f"F = {F:.4f}, t = {t:.4f}, t^2 = {t**2:.4f}")
    print(f"p(F) = {p_F:.6e}, p(t) = {p_t:.6e}")

    # statsmodels 가 같은 수를 주는지 맞대어 본다
    res = sm.OLS(y, sm.add_constant(x)).fit()
    print(f"statsmodels: F-statistic = {res.fvalue:.4f}, Prob (F-statistic) = {res.f_pvalue:.6e}")
    print(f"statsmodels: t = {res.tvalues[1]:.4f}, P>|t| = {res.pvalues[1]:.6e}")
    ```

    출력:

    ```
    SST = 990.5000, SSR = 960.5121, SSE = 29.9879, SSR + SSE = 990.5000
    SSR = b1^2 * Sxx = 960.5121
    F = 256.2401, t = 16.0075, t^2 = 256.2401
    p(F) = 2.325688e-07, p(t) = 2.325688e-07
    statsmodels: F-statistic = 256.2401, Prob (F-statistic) = 2.325688e-07
    statsmodels: t = 16.0075, P>|t| = 2.325688e-07
    ```

    **(1)** $960.5121 + 29.9879 = 990.5000$ 으로 분해가 맞고, $\hat\beta_1^2 S_{xx}$ 도 $960.5121$ 이다.

    **(2)** $F = 256.2401 = 16.0075^2$ 이고 두 $p$ 값이 $2.325688 \times 10^{-7}$ 으로 끝자리까지 같다.

    **(3)** `F-statistic` 은 기울기의 $t$ 값을 제곱한 것이고, `Prob (F-statistic)` 은 기울기 줄의 `P>|t|` 와 같은 수다. **요약표에서는 두 수가 달라 보인다.** 위 패널은 `2.33e-07` 로 찍는데 계수 표는 소수 셋째 자리까지만 찍어 `0.000` 이 되기 때문이다. 찍힌 꼴이 다를 뿐 같은 값이다. 설명변수가 하나인 회귀에서 `F-statistic` 줄은 계수 표에 없는 새 정보를 주지 않는다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff med" title="중간"></span>
고전적 가정 아래에서 단순선형회귀의 $\hat{\beta}_1$의 표집분포를 서술하라. 이 분포는 어떤 모수에 의존하는가?

</div>

??? success "풀이"
    고전적 가정($\varepsilon_i \sim N(0, \sigma^2)$, 독립) 아래에서

    $$
    \hat{\beta}_1 \sim N\left(\beta_1, \frac{\sigma^2}{\sum_{i=1}^n (x_i - \bar{x})^2}\right)
    $$

    이 분포는 참 기울기 $\beta_1$, 오차분산 $\sigma^2$, 설명변수 값들의 산포 $\sum(x_i - \bar{x})^2$에 의존한다. $X$의 산포가 클수록, 오차분산이 작을수록 추정이 정밀해진다.

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
단순선형회귀에서 $\hat{\sigma}^2 = \text{SSE}/(n-2)$가 $\sigma^2$의 불편추정량인 반면 $\text{SSE}/n$은 편향되는 이유를 설명하라.

</div>

??? success "풀이"
    잔차 $e_i = Y_i - \hat{Y}_i$는 (정규방정식에서 오는) 두 개의 선형 제약을 받으므로 자유롭게 변할 수 있는 것은 $n - 2$개뿐이다. 보조정리 1 이 이것을 「잔차가 사는 공간의 차원이 $n-2$」로 정확히 적어 $\text{SSE}/\sigma^2 \sim \chi^2_{n-2}$를 보였으므로

    $$
    E\left[\frac{\text{SSE}}{\sigma^2}\right] = n - 2 \implies E[\text{SSE}] = (n-2)\sigma^2 \implies E\left[\frac{\text{SSE}}{n-2}\right] = \sigma^2
    $$

    대신 $n$으로 나누면 $E[\text{SSE}/n] = (n-2)\sigma^2/n < \sigma^2$이 되어 $\sigma^2$을 과소추정한다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
어떤 연구자가 기울기를 높은 정밀도로 추정하려 한다. $\text{Var}(\hat{\beta}_1)$의 공식에 근거하여 표준오차를 줄이는 실용적인 전략 두 가지를 제시하라.

</div>

??? success "풀이"
    $\text{Var}(\hat{\beta}_1) = \sigma^2 / \sum(x_i - \bar{x})^2$에서

    1. **$X$ 값의 산포를 키운다.** $X$의 더 극단적인 값에서 자료를 모으면 $\sum(x_i - \bar{x})^2$이 커져 분산이 줄어든다. 실험 상황에서는 처치 수준을 촘촘하게 두지 말고 멀리 떨어뜨려 잡으라는 뜻이다.

    2. **표본크기 $n$을 늘린다.** 관측값이 많아지면 (새 관측값의 산포가 비슷하다면) $\sum(x_i - \bar{x})^2$이 $n$ 에 비례해 커지므로 분산은 대략 $n$ 에 반비례해 줄어든다.

    세 번째 전략은 외부 변동원을 통제하여(공변량을 넣거나 측정 정밀도를 높여) $\sigma^2$을 줄이는 것인데, 이는 모형 자체를 바꾸는 일이다.

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
본문은 $n = 25$, $x_0 = \bar{x}$에서 개별반응의 표준오차가 평균반응의 표준오차의 $5.10$배라고 했다. 일반적인 $n$에 대해 $x_0 = \bar{x}$에서 두 표준오차의 비를 $n$만의 식으로 나타내고, $n = 25$에서 본문의 수치가 나오는지 확인하라. 그리고 $n \to \infty$일 때 이 비가 어떻게 되는지, 그것이 뜻하는 바를 말하라.

</div>

??? success "풀이"
    요약표에서 $x_0 = \bar{x}$이면 $(x_0 - \bar{x})^2 / S_{xx} = 0$이므로 두 표준오차는

    $$
    \text{SE}_{\text{평균}} = s\sqrt{\frac{1}{n}}, \qquad \text{SE}_{\text{개별}} = s\sqrt{1 + \frac{1}{n}}
    $$

    이고 그 비는

    $$
    R(n) = \frac{\text{SE}_{\text{개별}}}{\text{SE}_{\text{평균}}} = \sqrt{\frac{1 + 1/n}{1/n}} = \sqrt{n + 1}
    $$

    $n = 25$이면 $R = \sqrt{26} = 5.0990$으로 본문의 $5.10$과 같다($1.020 / 0.200 = 5.10$).

    $n \to \infty$이면 $R(n) = \sqrt{n+1} \to \infty$이다. 평균반응의 표준오차는 $s/\sqrt{n} \to 0$으로 사라지지만 개별반응의 표준오차는 $s\sqrt{1 + 1/n} \to s$로 남기 때문이다.

    해석: 표본을 키우면 **회귀직선의 위치**는 얼마든지 정확히 알 수 있지만 **다음 한 관측값**은 끝까지 $\pm s$ 정도 틀린다. 자료를 더 모아서 지울 수 있는 불확실성과 그렇지 않은 불확실성이 갈리는 자리이고, 둘의 비가 발산한다는 것이 그 구분이 점근적으로 더 선명해진다는 뜻이다.

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
평균반응의 표준오차는 $x_0 = \bar{x}$에서 최솟값을 갖는다. 이 최솟값의 정확히 두 배가 되는 $x_0$을 $n$, $S_{xx}$, $\bar{x}$로 나타내라. 이어서 본문 그림의 설정($n = 25$, $\bar{x} = 5$, $S_{xx} = 225.7$, $x$는 $0$부터 $10$까지)에서 그 $x_0$을 구하고, 그 위치가 자료 범위와 어떤 관계인지 말하라.

</div>

??? success "풀이"
    평균반응의 표준오차는 $s\sqrt{v(x_0)}$, $v(x_0) = \dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}$이고 최솟값은 $x_0 = \bar{x}$에서 $s\sqrt{1/n}$이다. 두 배가 되려면 제곱근 안이 네 배여야 하므로

    $$
    \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}} = \frac{4}{n} \implies \frac{(x_0 - \bar{x})^2}{S_{xx}} = \frac{3}{n}
    $$

    따라서

    $$
    x_0 = \bar{x} \pm \sqrt{\frac{3\,S_{xx}}{n}}
    $$

    수치를 넣으면 $\dfrac{3 \times 225.7}{25} = 27.084$이고 $\sqrt{27.084} = 5.2042$이므로

    $$
    x_0 = 5 \pm 5.204 = -0.204 \quad \text{또는} \quad 10.204
    $$

    자료는 $0 \le x \le 10$, 곧 중심에서 반폭 $5$까지만 있다. 두 배가 되는 지점은 $5.204$로 그 바깥이다.

    해석: **이 설계에서는 관측 범위 안에서 평균반응의 신뢰대가 아무리 넓어져도 중심에서의 두 배를 넘지 못한다.** 본문 그림에서 초록 영역이 이차함수로 벌어져 보여도 $1/n$에 비해 대단히 커지는 것은 자료를 벗어난 다음의 일이다. $x$ 가 고르게 퍼진 설계에서 신뢰대가 정말로 못 쓰게 되는 것은 외삽을 할 때라는 점을 수치가 말해 준다($x$ 가 한쪽에 몰려 있고 외딴 점이 하나 있는 설계라면 범위 안에서도 $(x_0-\bar x)^2/S_{xx}$ 가 $3/n$ 을 넘을 수 있다).

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
정리 1의 $t$ 통계량이 아예 정의되지 않는 두 가지 극단적인 설계를 생각한다.

(a) 모든 $x_i$가 같은 값인 경우.

(b) $n = 2$이고 $x_1 \ne x_2$인 경우.

각각에서 정리 1의 어느 조각이 무너지는지 밝히고, 두 조각이 서로 다른 조각임을 설명하라. 또 정리 1이 뜻을 갖기 위한 $n$과 설계의 최소 조건을 말하라.

</div>

??? success "풀이"
    **(a) 모든 $x_i = c$.** 이때 $\bar{x} = c$이고

    $$
    S_{xx} = \sum_{i=1}^n (x_i - \bar{x})^2 = 0
    $$

    $\hat{\beta}_1$의 분모가 $0$이므로 OLS 추정량 자체가 존재하지 않는다. 표준오차 $s\sqrt{1/S_{xx}}$도 발산한다. 자료가 $x$의 한 지점에만 있으면 기울기에 대한 정보가 전혀 없으니 당연하다. 참고로 잔차 쪽은 무너지지 않는다. 어떤 직선이든 $(c,\ \bar y)$ 를 지나야 하므로 적합값이 모두 $\bar y$ 로 정해지고 [SSE](../../glossary.md#sse) 는 계산된다. 다만 이때 $V = \operatorname{span}\{\mathbf 1, \mathbf x\}$ 의 차원이 $1$ 로 줄어 잔차가 사는 공간의 차원이 $n - 1$ 이 되므로(보조정리 1), $n-2$ 로 나눈 $s^2$ 은 더 이상 불편이 아니다.

    **(b) $n = 2$, $x_1 \ne x_2$.** 이번에는 $S_{xx} > 0$이므로 $\hat{\beta}_1 = (y_2 - y_1)/(x_2 - x_1)$이 잘 정의된다. 무너지는 것은 $\sigma^2$의 추정 쪽이다. 직선은 두 점을 정확히 지나므로 $\hat{y}_i = y_i$, 곧

    $$
    s^2 = \frac{\sum_{i=1}^2 (y_i - \hat{y}_i)^2}{n - 2} = \frac{0}{0}
    $$

    자유도가 $n - 2 = 0$이고 $t_0$ 분포는 존재하지 않는다.

    **두 조각의 구별.** (a)는 **분자 쪽 정보**, 곧 $\hat{\beta}_1$을 만들 수 있는 $x$의 산포가 없는 경우다. (b)는 **분모 쪽 정보**, 곧 잔차로 $\sigma^2$을 재는 자유도가 없는 경우다. 정리 1의 증명에서 (a)는 2단계·3단계를, (b)는 5단계·7단계를 깨뜨린다. 서로 독립적인 두 요구조건이다.

    **최소 조건.** $S_{xx} > 0$(서로 다른 $x$ 값이 적어도 둘)이고 $n \ge 3$이어야 한다. 두 조건은 어느 하나가 다른 하나를 함의하지 않는다. $n = 100$이어도 모든 $x_i$가 같으면 (a)에 걸리고, $x$가 서로 달라도 $n = 2$면 (b)에 걸린다.

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff hard" title="어려움"></span>
$d = \lvert x_0 - \bar{x} \rvert$라 하자. $d$가 커질 때 평균반응의 표준오차가 기울기의 표준오차만으로 결정됨을 보여라. 구체적으로

$$
\lim_{d \to \infty} \frac{\text{SE}(\hat{\beta}_0 + \hat{\beta}_1 x_0)}{d} = \text{SE}(\hat{\beta}_1)
$$

임을 보이고, 본문 그림의 설정($n = 25$, $S_{xx} = 225.7$, $s = 1$)에서 $x_0 = 12$일 때 근사 $d \cdot \text{SE}(\hat{\beta}_1)$이 참값 $0.507$에 얼마나 가까운지 수치로 비교하라. 또 이 근사의 상대오차(참값을 기준으로 잰 과소평가의 비율)가 $5\%$ 이내가 되는 $x_0$의 범위를 구하고, 그 결과를 해석하라.

</div>

??? success "풀이"
    **극한.** 요약표에서

    $$
    \frac{\text{SE}(\hat{\beta}_0 + \hat{\beta}_1 x_0)}{d} = \frac{s}{d}\sqrt{\frac{1}{n} + \frac{d^2}{S_{xx}}} = s\sqrt{\frac{1}{n d^2} + \frac{1}{S_{xx}}}
    $$

    $d \to \infty$이면 첫 항이 $0$으로 가므로

    $$
    \lim_{d \to \infty} \frac{\text{SE}(\hat{\beta}_0 + \hat{\beta}_1 x_0)}{d} = s\sqrt{\frac{1}{S_{xx}}} = \text{SE}(\hat{\beta}_1) \qquad \square
    $$

    곧 멀리서는 $\text{SE}(\hat{\beta}_0 + \hat{\beta}_1 x_0) \approx d \cdot \text{SE}(\hat{\beta}_1)$이다. 지렛대가 $d$인 자리에서 기울기 오차가 그대로 $d$배로 증폭된 것이 전부이고, 직선의 높이를 추정한 몫 $1/n$은 묻혀 버린다.

    **수치 비교.** $s = 1$, $S_{xx} = 225.7$이므로 $\text{SE}(\hat{\beta}_1) = 1/\sqrt{225.7} = 0.06656$이다. $x_0 = 12$이면 $d = 7$이고

    - 근사: $7 \times 0.06656 = 0.4659$
    - 참값: $\sqrt{0.04 + 49/225.7} = \sqrt{0.25710} = 0.5071$

    근사는 참값의 $0.4659/0.5071 = 0.919$, 곧 $8.1\%$ 과소평가다. 관측 범위 끝에서 $2$만큼 나간 자리에서도 아직 $1/n$ 조각이 무시할 만하지 않다.

    **$5\%$ 이내가 되는 범위.** 위의 $8.1\%$ 와 같은 자로, 곧 참값을 기준으로 잰다. 근사는 늘 참값보다 작으므로 상대오차는 $1 - \text{근사}/\text{참값}$ 이고, 그 비는

    $$
    \frac{\text{근사}}{\text{참값}} = \frac{d/\sqrt{S_{xx}}}{\sqrt{1/n + d^2/S_{xx}}} = \frac{1}{\sqrt{1 + \dfrac{S_{xx}}{n d^2}}}
    $$

    이다. 이 값이 $0.95$ 이상이어야 하므로

    $$
    1 + \frac{S_{xx}}{n d^2} \le \frac{1}{0.95^2} = 1.10803 \implies d^2 \ge \frac{S_{xx}}{0.10803\,n} = \frac{225.7}{2.7008} = 83.57
    $$

    따라서 $d \ge 9.142$, 곧 $x_0 \le -4.142$ 또는 $x_0 \ge 14.142$이다.

    해석: "평균반응의 불확실성은 사실 기울기의 불확실성이다"라는 그림은 **중심에서 자료의 반폭 $5$ 의 두 배 가까이($d \ge 9.142$) 떨어져 자료 범위($0 \le x \le 10$) 밖으로 한참 나가야** 비로소 $5\%$ 안에 들어온다. 그 영역의 예측은 본문이 말한 대로 "모형이 계속 맞다면"이라는 가정 위에서만 뜻을 갖는다. 곧 이 깔끔한 근사가 정확해지는 곳은 정확히 그 근사를 믿어서는 안 되는 곳이다.

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff hard" title="어려움"></span>
$R(x_0) = \dfrac{\text{SE}_{\text{개별}}(x_0)}{\text{SE}_{\text{평균}}(x_0)}$으로 두자. $R$가 $\lvert x_0 - \bar{x} \rvert$의 감소함수임을 보이고 $\lvert x_0 - \bar{x} \rvert \to \infty$에서의 극한을 구하라. 본문 그림의 설정($n = 25$, $\bar{x} = 5$, $S_{xx} = 225.7$)에서 $R(5) = 5.10$, $R(12) = 2.21$을 확인하고, $R(x_0) = 2$가 되는 $x_0$을 구하라. 끝으로 본문의 "외삽은 신뢰대를 빠르게 망가뜨리지만 예측대는 상대적으로 덜 흔든다"가 $R$의 단조성과 같은 말임을 설명하라.

</div>

??? success "풀이"
    **단조성과 극한.** $v(x_0) = \dfrac{1}{n} + \dfrac{(x_0 - \bar{x})^2}{S_{xx}}$로 두면 요약표에서

    $$
    R(x_0) = \frac{s\sqrt{1 + v(x_0)}}{s\sqrt{v(x_0)}} = \sqrt{\frac{1 + v}{v}} = \sqrt{1 + \frac{1}{v}}
    $$

    $v$는 $d = \lvert x_0 - \bar{x} \rvert$에 대해 $d^2/S_{xx}$만큼 늘어나므로 $d$의 증가함수이고, $1/v$는 $v$의 감소함수이므로 $R$는 $d$의 **감소**함수다. 또 $d \to \infty$이면 $v \to \infty$이므로

    $$
    \lim_{d \to \infty} R = \sqrt{1 + 0} = 1
    $$

    **수치 확인.** $x_0 = 5 = \bar{x}$이면 $v = 1/25 = 0.04$이고

    $$
    R = \sqrt{1 + 25} = \sqrt{26} = 5.099 \approx 5.10
    $$

    $x_0 = 12$이면 $v = 0.04 + 49/225.7 = 0.25710$이고

    $$
    R = \sqrt{1 + \frac{1}{0.25710}} = \sqrt{1 + 3.8895} = \sqrt{4.8895} = 2.211 \approx 2.21
    $$

    둘 다 본문의 값과 같다.

    **$R = 2$가 되는 자리.** $1 + 1/v = 4$에서 $v = 1/3$이므로

    $$
    \frac{(x_0 - \bar{x})^2}{S_{xx}} = \frac{1}{3} - \frac{1}{25} = 0.29333 \implies (x_0 - \bar{x})^2 = 0.29333 \times 225.7 = 66.21
    $$

    $\lvert x_0 - 5 \rvert = 8.137$이므로 $x_0 = -3.14$ 또는 $x_0 = 13.14$다.

    **해석.** $R$가 단조감소한다는 것은 분모가 분자보다 빠르게 커진다는 말이다. $d$가 커질 때 $\text{SE}_{\text{평균}} = s\sqrt{v}$는 $v$와 함께 한없이 커지는데 $\text{SE}_{\text{개별}} = s\sqrt{1 + v}$에는 언제나 상수 $1$이 깔려 있어 늘어나는 비율이 작다. 본문의 수치로는 $\bar{x}$에서 $x_0 = 12$로 가며 평균반응의 표준오차가 $0.200 \to 0.507$로 $2.54$배 되는 동안 개별반응은 $1.020 \to 1.121$로 $1.10$배밖에 되지 않았다. 외삽에서 신뢰대가 상대적으로 크게 망가지고 예측대가 덜 흔들린다는 본문의 말이 바로 $R$의 감소다. 극한 $R \to 1$은 아주 먼 외삽에서는 두 구간이 사실상 같아진다는 뜻이고, 그 지점에서는 "평균을 맞히는 일"과 "한 관측값을 맞히는 일"의 난이도 차이가 없어진다. 추정의 불확실성이 잡음을 압도해 버렸기 때문이다.

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
정리 3의 예측오차는 $n$개의 훈련 관측값과 새 오차 $\varepsilon$까지 모두 $n + 1$개의 확률변수를 담고 있다. 그런데도 자유도는 $n - 1$이 아니라 $n - 2$다.

(a) 분자 $\hat{y}_0 - y_0$의 분포가 정리 3의 3단계에서 얻은 분산을 갖는 정규분포임을 쓰고, 이때 $\varepsilon$의 독립성이 어디에 쓰이는지 밝혀라.

(b) 분자와 $s$가 독립인 이유를 두 단계로 나누어 설명하라.

(c) 그 결과 자유도가 $n - 2$에 머무르는 까닭을 말하라.

</div>

??? success "풀이"
    **(a) 분자의 분포.** 1단계의 분해를 풀어 쓰면

    $$
    \hat{y}_0 - y_0 = (\hat{\beta}_0 - \beta_0) + (\hat{\beta}_1 - \beta_1)x_0 - \varepsilon
    $$

    앞의 두 항은 훈련자료의 $y_i$들의 선형결합이고 $\varepsilon$은 새 관측값의 오차이므로, 전체는 서로 독립인 정규확률변수들의 선형결합이고 따라서 정규다. 평균은 두 추정량이 불편이고 $E[\varepsilon] = 0$이므로 $0$이다. 분산은 $\varepsilon$이 $\hat{\beta}_0$, $\hat{\beta}_1$과 **독립**이기 때문에 공분산 항이 사라져 단순히 더해진다.

    $$
    \hat{y}_0 - y_0 \sim N\!\left(0,\; \sigma^2\!\left(1 + \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}}\right)\right)
    $$

    $\varepsilon$이 훈련자료와 상관이 있었다면 $-2\,\text{Cov}\big(\hat{\beta}_0 + \hat{\beta}_1 x_0,\, \varepsilon\big)$이 남아 분산이 저 모양이 되지 않는다.

    **(b) 분자와 $s$의 독립.** 두 단계로 나뉜다.

    1. **훈련자료 안에서.** $s^2 = \sum (y_i - \hat{y}_i)^2 / (n-2)$는 잔차들의 함수다. 정규오차 OLS에서 적합값(따라서 $\hat{\beta}_0$, $\hat{\beta}_1$)과 잔차는 서로 독립이다. 그러므로 $(\hat{\beta}_0 - \beta_0) + (\hat{\beta}_1 - \beta_1)x_0$은 $s^2$과 독립이다. 정리 1의 7단계가 쓴 사실과 같은 것이다.

    2. **새 관측값 쪽.** $\varepsilon$은 훈련자료 전체와 독립이므로 특히 훈련 잔차들과 독립이고, 따라서 $s^2$과 독립이다.

    분자는 1의 부분과 $-\varepsilon$의 합이고 둘 다 $s^2$과 독립이며, 두 부분이 서로도 독립이므로 분자 전체가 $s^2$과 독립이다. 이것으로 $t$ 분포의 정의에 필요한 "정규 $\perp$ 카이제곱" 조건이 갖추어진다.

    **(c) 자유도.** $t$ 분포의 자유도는 분자가 아니라 **분모의 카이제곱 자유도**가 정한다. $s^2$은 오직 훈련자료의 잔차로만 계산되고 그 잔차는 정규방정식의 두 제약을 받으므로 변할 수 있는 것은 $n - 2$개, 곧 $(n-2)s^2/\sigma^2 \sim \chi^2_{n-2}$이다. 새 관측값은 모형을 다시 적합하는 데 쓰이지 않았으므로 $s^2$에 아무 기여도 하지 않는다. $\varepsilon$이 한 것은 분자의 분산에 $\sigma^2$을 더한 것, 곧 표준오차의 근호 안에 $1$을 넣은 것뿐이다.

    해석: $\varepsilon$은 **불확실성은 키우지만 정보는 주지 않는다.** 자유도는 "$\sigma^2$을 얼마나 잘 아는가"를 재는 척도이고, 새 관측값은 그 질문에 아무 답도 하지 않으므로 척도가 그대로인 것이다. 만약 새 점까지 넣어 다시 적합한다면 $s^2$의 자유도는 $n - 1$이 되겠지만, 그것은 이미 관측한 $y_0$을 쓰는 것이므로 예측 문제가 아니다.

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
연습문제 3은 기울기의 표준오차를 줄이려면 $x$를 멀리 떨어뜨리라고 답했다. 이 조언을 끝까지 밀어 본다. 본문 그림의 설정은 $n = 25$개의 $x$가 $0$부터 $10$까지 고르게 놓여 $S_{xx} = 225.7$이었다. 대신 같은 $25$개를 양 끝에만 몰아 $x = 0$에 $13$개, $x = 10$에 $12$개 둔 설계를 생각하자. $\sigma$는 두 설계에서 같다고 본다.

(a) 새 설계의 $\bar{x}$와 $S_{xx}$를 구하고, 기울기의 표준오차가 몇 배로 줄어드는지 계산하라.

(b) $x_0 = 5$에서 평균반응의 표준오차를 두 설계에서 비교하라. (a)의 이득이 여기에도 그대로 나타나는가?

(c) (b)의 결과를 요약표의 두 분산 조각으로 설명하라.

(d) 그럼에도 양 끝 설계를 권하지 않을 통계적 이유를 하나 말하라.

</div>

??? success "풀이"
    **(a) 새 설계의 $S_{xx}$.**

    $$
    \bar{x} = \frac{13 \times 0 + 12 \times 10}{25} = \frac{120}{25} = 4.8
    $$

    $$
    S_{xx} = 13(0 - 4.8)^2 + 12(10 - 4.8)^2 = 13 \times 23.04 + 12 \times 27.04 = 299.52 + 324.48 = 624.0
    $$

    기울기의 표준오차는 $s/\sqrt{S_{xx}}$이므로 비는

    $$
    \frac{\sqrt{225.7}}{\sqrt{624.0}} = \sqrt{0.36170} = 0.6014
    $$

    곧 $0.601$배, 약 $40\%$ 줄어든다. $s = 1$이면 $0.0666 \to 0.0400$이다. 연습문제 3의 조언이 그대로 먹힌다.

    **(b) $x_0 = 5$에서의 평균반응.** 고른 설계에서는 $x_0 = \bar{x} = 5$이므로

    $$
    \text{SE} = s\sqrt{\frac{1}{25} + 0} = \sqrt{0.04} = 0.2000
    $$

    양 끝 설계에서는 $\bar{x} = 4.8$이므로 $(x_0 - \bar{x})^2 = 0.04$이고

    $$
    \text{SE} = s\sqrt{\frac{1}{25} + \frac{0.04}{624.0}} = \sqrt{0.04 + 0.0000641} = \sqrt{0.0400641} = 0.2002
    $$

    $0.2000$에서 $0.2002$로, 이득이 전혀 없다(오히려 $0.08\%$ 나쁘다). (a)의 $40\%$ 개선은 여기에 나타나지 않는다.

    **(c) 두 조각으로 본 설명.** 요약표의 평균반응 표준오차는

    $$
    s\sqrt{\underbrace{\frac{1}{n}}_{\text{높이}} + \underbrace{\frac{(x_0 - \bar{x})^2}{S_{xx}}}_{\text{기울기}}}
    $$

    설계를 바꿔서 줄인 것은 **기울기 조각**뿐이다. 그런데 $x_0$이 $\bar{x}$ 근처면 그 조각은 애초에 거의 $0$이고, 남는 것은 $1/n = 0.04$인 **높이 조각**인데 이것은 $n$에만 달렸으므로 $x$를 어떻게 배치해도 꿈쩍하지 않는다. 본문 그림의 말로 하면, 양 끝 설계가 얇게 만든 것은 초록 영역이고 중심에서 보이는 것은 파란 영역이다.

    이득이 나타나는 곳은 지렛대가 긴 자리다. $x_0 = 12$에서는 $(12 - 4.8)^2 / 624.0 = 0.08308$이므로 $\text{SE} = \sqrt{0.12308} = 0.3508$인데, 고른 설계의 $0.5071$보다 $31\%$ 작다. 설계 개선의 값어치는 전부 바깥쪽에 있다.

    **(d) 권하지 않을 이유.** 서로 다른 $x$ 값이 둘뿐이면 **직선 가정을 검증할 수 없다.** 두 점을 지나는 직선은 언제나 하나 있으므로, 참 관계가 곡선이어도 자료는 어떤 모순도 보여 주지 않는다. 적합의 결여(lack of fit)를 재려면 셋 이상의 서로 다른 $x$ 수준이 필요하다. 요컨대 양 끝 설계는 "모형이 맞다"는 가정이 옳을 때 가장 효율적인 설계이면서 바로 그 가정을 검사할 능력을 모두 포기한 설계다. 중간 수준을 몇 개 남겨 두는 것이 이 효율을 조금 내주고 모형 진단을 사는 거래다.

---

## 정리하며

계수와 예측값의 **표집분포**가 모든 추론의 근거다.

$$
\frac{\hat\beta_1-\beta_1}{s/\sqrt{S_{xx}}}\sim t_{n-2},
\qquad
\frac{\hat\beta_0-\beta_0}{s\sqrt{1/n+\bar x^2/S_{xx}}}\sim t_{n-2}
$$

- **자유도가 $n-2$ 다.** 절편과 기울기 두 모수를 추정했으므로 둘을 잃는다. 설명변수가 $p$ 개인 다중회귀에서는 절편까지 $p+1$ 개를 추정하므로 $n-p-1$ 이다(1 절 쪽지의 $p$ 는 절편 열까지 센 열의 수라 거기서는 $n-p$ 로 적었다).
- **절편은 $x_0 = 0$ 에서의 평균반응이다.** 그래서 표준오차에 $\bar x^2/S_{xx}$ 이 들어 있고, $x = 0$ 이 자료에서 멀수록 부정확해진다(따름정리 1).
- **$S_{xx}=\sum(x_i-\bar x)^2$ 이 분모에 있다.** **설명변수가 넓게 퍼져 있을수록 기울기가 정밀하게 추정된다**는 뜻이다. 다만 $x$ 를 양 끝에만 몰면 직선 가정을 검사할 수 없게 되므로 중간 수준을 몇 개 남겨 둔다(연습문제 10).
- **세 가지 분포를 구별해야 한다.** 계수의 분포, 주어진 점에서 **기대반응**의 분포, 그리고 **개별 예측값**의 분포. 마지막 것이 오차항(error term)의 분산만큼 더 넓다.
- **그래서 예측구간이 신뢰구간보다 넓다.** 평균을 맞히는 것과 다음 관측 하나를 맞히는 것은 다른 일이다.
- **기울기의 $F$ 검정은 $t$ 검정의 제곱이다.** $SST = SSR + SSE$ 로 변동을 가르면 $F = MSR/MSE = t^2 \sim F_{1,\,n-2}$ 이고 두 $p$ 값이 같다. 귀무가설은 「모든 관측값의 평균이 하나다」이고, 그 하나를 $\bar y$ 로 추정하므로 전체 자유도가 $n-1$ 이다(정리 4). 일원배치 분산분석의 표와 같은 표다.
- **정규성이 필요한 곳이 여기다.** $t$ 분포가 정확히 나오려면 오차가 정규여야 하며, 아니면 대표본 근사다. 다만 그 근사가 구해 주는 것은 계수와 평균반응까지다 — 개별반응의 예측구간은 새 오차 $\varepsilon$ 의 분포 자체에 기대므로 표본이 커져도 정규성이 필요하다.

다음 절 **[일반 OLS 추정량의 표집분포](sampling_dist_general.md)**로 넘어간다. 거기서는 계수의 공분산 행렬 $\sigma^2(\mathbf X^\top\mathbf X)^{-1}$ 하나에서 이 쪽의 네 결과(기울기·절편·평균반응·새 관측값)가 한꺼번에 다시 나온다.
