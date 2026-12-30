# 편향–분산 분해와 평균제곱오차

## 개요

두 사람이 과녁에 활을 쏜다. 한 사람의 화살은 과녁의 한가운데를 중심으로 넓게 흩어진다. 다른 사람의 화살은 가운데에서 조금 왼쪽으로 치우쳤지만 한곳에 촘촘히 모인다.

**누가 더 잘 쏘는가? 추정량을 고를 때도 치우치지 않은 쪽을 언제나 골라야 하는가?**

앞의 두 절에서 같은 자료에 다른 답이 나왔다. 버스의 간격 $\theta$ 를 적률법은 기다린 시간의 평균의 두 배로, 최대가능도는 가장 오래 기다린 시간으로 추정했다. 어느 쪽을 믿을지 정하려면 추정량을 재는 자가 있어야 한다. 최대가능도 쪽의 치우침을 고친 다음 둘을 견준 결과는 연습문제 4에 있다.

추정량도 활쏘기와 같다. 참값이 과녁의 한가운데이고, 표본을 새로 뽑을 때마다 화살이 하나씩 날아간다. 치우친 정도와 흩어진 정도를 따로 재고, 둘을 하나로 합치는 식을 세운 다음, 일부러 조금 치우치게 해서 더 가까워지는 추정량을 만들어 본다.

---

## 1. 치우침과 흩어짐

<div class="defn" markdown>

### 정의 1. 추정량의 편향 { .dfn }

$\hat{\theta}$를 확률표본 $X_1, X_2, \ldots, X_n$에 기반한 모수 $\theta$의 추정량이라 하자. $\hat{\theta}$의 **편향**(bias)은 다음과 같이 정의된다.

$$\text{Bias}(\hat{\theta}) = E[\hat{\theta}] - \theta$$

$\text{Bias}(\hat{\theta}) = 0$이면, 즉 모든 $\theta$에 대해 $E[\hat{\theta}] = \theta$이면 추정량이 **불편**(unbiased)이라 하고, 그런 추정량을 **불편추정량**(unbiased estimator)이라 한다.

가능한 모든 표본에 걸쳐 평균했을 때 참값에서 어느 쪽으로 얼마나 벗어나는지를 나타낸다. 양수면 과대추정, 음수면 과소추정이다.

</div>

<div class="defn" markdown>

### 정의 2. 추정량의 분산 { .dfn }

추정량 $\hat{\theta}$의 **분산**은 표본이 달라질 때 그것이 얼마나 요동치는지를 잰다.

$$\text{Var}(\hat{\theta}) = E\left[(\hat{\theta} - E[\hat{\theta}])^2\right]$$

표본이 바뀔 때 추정값이 얼마나 흔들리는지를 나타낸다. 그 제곱근 $\text{SD}(\hat{\theta}) = \sqrt{\text{Var}(\hat{\theta})}$ 가 $\hat\theta$ 의 **표준오차**(standard error)다.

</div>

화살이 한가운데에서 얼마나 떨어지는지는 둘이 함께 정한다. 떨어진 거리의 제곱을 평균한 것이 다음 양이다.

<div class="defn" markdown>

### 정의 3. 평균제곱오차 { .dfn }

$\hat{\theta}$를 모수 $\theta$의 추정량이라 하자. **평균제곱오차**(mean squared error, MSE)는 다음과 같다.

$$\text{MSE}(\hat{\theta}) = E\left[(\hat{\theta} - \theta)^2\right]$$

이는 추정량과 참 모수의 차를 제곱한 값을 가능한 모든 표본에 걸쳐 평균한 것이다.

</div>

---

## 2. 편향–분산 분해

세 양은 식 하나로 묶인다.

<div class="thmbox" markdown>

### 정리 1. 편향–분산 분해 { .thm }

분산이 유한한($E[\hat\theta^2] < \infty$) 임의의 추정량 $\hat\theta$ 에 대해

$$
\text{MSE}(\hat{\theta}) = \operatorname{Var}(\hat{\theta}) + \bigl[\text{Bias}(\hat{\theta})\bigr]^2
$$

이다. 여기서 $\text{Bias}(\hat\theta) = E[\hat\theta] - \theta$ 다. 두 항이 모두 음이 아니므로

$$
\text{MSE}(\hat\theta) \ge \operatorname{Var}(\hat\theta),
\qquad
\text{MSE}(\hat\theta) \ge \bigl[\text{Bias}(\hat\theta)\bigr]^2
$$

이고, $\hat\theta$ 가 불편이면 $\text{MSE}(\hat\theta) = \operatorname{Var}(\hat\theta)$ 다.

</div>

??? proof "증명"

    $E[\hat\theta]$ 를 **끼워 넣고 빼는 것**이 전부다. $\mu_{\hat\theta} = E[\hat\theta]$ 라 두면

    $$
    \hat\theta - \theta = \underbrace{(\hat\theta - \mu_{\hat\theta})}_{\text{무작위 요동}} + \underbrace{(\mu_{\hat\theta} - \theta)}_{\text{상수 — 편향}}
    $$

    다. 제곱해 기댓값을 취하면 세 항이 나온다.

    $$
    E\bigl[(\hat\theta-\theta)^2\bigr]
    = E\bigl[(\hat\theta - \mu_{\hat\theta})^2\bigr]
    + 2(\mu_{\hat\theta}-\theta)\,\underbrace{E\bigl[\hat\theta - \mu_{\hat\theta}\bigr]}_{=\,0}
    + (\mu_{\hat\theta}-\theta)^2
    $$

    가운데 항이 **편차의 기댓값이 0 이라서** 사라진다. 둘째 항의 $(\mu_{\hat\theta}-\theta)$ 는 상수이므로 기댓값 밖으로 나올 수 있었다. 남은 두 항이 분산과 편향의 제곱이다. $\square$

    **2장에서 본 분해와 같은 꼴이다.** 평균이 제곱편차를 최소화한다는 정리([평균, 중앙값, 최빈값](../../ch02/center/mean_median_mode.md) 정리 1)가 $\sum(x_i-a)^2 = \sum(x_i-\bar x)^2 + n(\bar x - a)^2$ 를 주었는데, 여기서는 표본 대신 추정량의 표집분포(sampling distribution) 위에서 같은 일을 한다. **"중심에서 벗어난 만큼 제곱으로 손해"** 라는 구조가 반복된다.

추정량의 표집분포 위에 두 항을 표시하면 이 식이 무엇을 말하는지 한눈에 보인다.

![평균제곱오차의 두 항](./img/mse_decomposition.png)

두 항이 재는 것이 서로 다르다. **편향은 분포의 중심이 어디에 있는지**를 재므로 참값과 중심 사이의 거리 하나로 정해지고, **분산은 그 중심 둘레로 얼마나 흩어지는지**를 재므로 중심이 어디에 있든 상관이 없다. 그래서 한쪽이 0이어도 다른 쪽은 얼마든지 클 수 있다.

정리를 가장 간단한 추정량에 써 보자.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 표본평균(sample mean)의 평균제곱오차. $X_1, \ldots, X_n$을 평균 $\mu$, 분산 $\sigma^2$인 i.i.d. 확률변수라 하자. 표본평균은 $\bar{X} = \frac{1}{n}\sum X_i$이다.

</div>

??? success "풀이"
    **편향:** $E[\bar{X}] = \mu$이므로 $\text{Bias}(\bar{X}) = 0$ (불편).

    **분산:** $\text{Var}(\bar{X}) = \sigma^2/n$.

    **MSE(mean squared error):** $\text{MSE}(\bar{X}) = 0 + \sigma^2/n = \sigma^2/n$.

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 두 사람의 활. 가로 방향만 본다. 첫째 사람의 화살은 한가운데를 중심으로 표준편차 $3\,\text{cm}$ 로 흩어지고, 둘째 사람의 화살은 왼쪽으로 $1\,\text{cm}$ 치우친 자리를 중심으로 표준편차 $1\,\text{cm}$ 로 흩어진다. 누구의 화살이 한가운데에 더 가까운가?

</div>

??? success "풀이"
    한가운데에서 떨어진 거리의 제곱을 평균하면 첫째 사람은 $3^2 + 0^2 = 9$, 둘째 사람은 $1^2 + (-1)^2 = 2$ 다. 치우친 둘째 사람이 평균적으로 훨씬 가깝다. 제곱근을 취하면 $3\,\text{cm}$ 대 $1.4\,\text{cm}$ 다.

    치우침이 $\sqrt{8} = 2.8\,\text{cm}$ 를 넘으면 승부가 뒤집힌다. 치우친 것이 언제나 낫다는 말이 아니라, 두 양을 합쳐 보아야 안다는 말이다.

### 과녁 네 개

두 양이 각각 크고 작은 경우를 모으면 네 가지다.

![편향과 분산의 네 가지 조합](./img/bias_variance_dartboard.png)

오른쪽 위와 왼쪽 아래는 서로 다른 방식으로 나쁘다. 흩어지기만 한 쪽(오른쪽 위)은 여러 번 쏘아 평균을 내면 한가운데로 모인다. 치우친 쪽(왼쪽 아래)은 아무리 여러 번 쏘아도 중심이 돌아오지 않는다. **자료를 더 모으는 일은 흩어짐에는 약이 되지만, 표본크기와 함께 줄지 않는 치우침에는 약이 되지 않는다.** 표본이 커지면 저절로 사라지는 치우침도 있는데 연습문제 3 에서 다룬다.

---

## 3. 일부러 치우치게 해서 더 가까워지기

분해식은 두 항의 합이다. 그렇다면 치우침을 조금 늘리고 흩어짐을 많이 줄여 합을 작게 만들 수 있지 않을까. 표본평균으로 해 본다.

$X_1, \ldots, X_n$ 을 평균 $\mu$, 분산 $\sigma^2$ 인 모집단에서 뽑고, 표본평균을 $0$ 쪽으로 $\lambda$ 배($0 < \lambda < 1$) 줄인 **축소추정량**(shrinkage estimator) $\hat\mu_\lambda = \lambda\bar X$ 를 생각하자.

| | 편향 | 분산 | 평균제곱오차 |
|:---|:---:|:---:|:---:|
| $\bar X$ | $0$ | $\sigma^2/n$ | $\sigma^2/n$ |
| $\lambda\bar X$ | $(\lambda - 1)\mu$ | $\lambda^2\sigma^2/n$ | $\lambda^2\sigma^2/n + (1-\lambda)^2\mu^2$ |

<div class="thmbox" markdown>

### 정리 2. 조금 줄이면 언제나 이득이다 { .thm }

$0 < \sigma^2 < \infty$ 이면 $\text{MSE}(\lambda\bar X) < \text{MSE}(\bar X)$ 인 $\lambda < 1$ 이 언제나 있고, 평균제곱오차를 가장 작게 하는 값은

$$
\lambda^* = \frac{\mu^2}{\mu^2 + \sigma^2/n}
$$

이다. 그때의 평균제곱오차는 $\lambda^*\sigma^2/n$ 이다.

</div>

??? proof "증명"

    $v = \sigma^2/n$ 이라 하면 $m(\lambda) = \lambda^2 v + (1-\lambda)^2\mu^2$ 은 $\lambda$ 의 이차식이고 최고차항의 계수 $v + \mu^2$ 이 양수다. 미분하면

    $$
    m'(\lambda) = 2\lambda v - 2(1-\lambda)\mu^2 = 0
    \quad\Longrightarrow\quad
    \lambda^* = \frac{\mu^2}{\mu^2 + v}
    $$

    이다. $v > 0$ 이므로 $\lambda^* < 1$ 이고, 이차식이 $\lambda^*$ 에서 가장 작으므로 $m(\lambda) < m(1) = v$ 인 $\lambda$ 가 $1$ 의 바로 왼쪽에 있다. $1 - \lambda^* = v/(\mu^2 + v)$ 를 넣으면

    $$
    m(\lambda^*) = \frac{\mu^4 v + v^2\mu^2}{(\mu^2+v)^2} = \frac{\mu^2 v}{\mu^2 + v} = \lambda^* v
    $$

    이다. $\square$

![축소계수에 따른 분산, 편향제곱, 평균제곱오차](./img/shrinkage_mse.png)

그림은 $\mu = 1$, $\sigma = 1$, $n = 4$ 인 경우다. 오른쪽 끝 $\lambda = 1$ 이 표본평균이고, 편향이 $0$ 이라 평균제곱오차가 분산 $0.25$ 와 같다. $\lambda$ 를 조금 줄이면 분산은 곧바로 일차로 줄어드는데 편향의 제곱은 이차로 천천히 커진다. 그래서 **처음 조금은 언제나 이득**이다. $\lambda^* = 0.8$ 에서 평균제곱오차가 $0.20$ 까지 내려간다. 더 줄이면 편향이 앞질러 손해가 된다.

공짜는 아니다. $\lambda^*$ 에는 모르는 $\mu$ 가 들어 있다. 실제로 쓰려면 얼마나 줄일지를 자료나 사전 정보로 정해야 하고, 잘못 정하면 표본평균보다 나빠진다. 정규모집단의 평균을 셋 이상 한꺼번에 추정할 때, 줄일 양을 자료에서 정하고도 참값이 무엇이든 오차의 합을 줄이는 것이 **제임스–스타인 추정량**이며, 7장 [효율성과 크라메르–라오 하한](../../ch07/theory/efficiency_crlb.md) 연습문제 9 가 다룬다.

---

## 4. 평균제곱오차로 비교할 때 조심할 것

**불편추정량끼리는 분산만 보면 된다.** 편향이 $0$ 이면 평균제곱오차가 곧 분산이다. 두 기준은 편향을 허락할 때 비로소 갈라진다.

**참값에 따라 승자가 바뀔 수 있다.** 평균제곱오차는 $\theta$ 의 함수다. 앞 절의 $0.8\bar X$ 는 $\mu = 1$ 에서 이기지만 $\mu = 10$ 이면 편향의 제곱만 $4$ 여서 크게 진다. 어디서 비교하는지를 말하지 않으면 「어느 추정량이 낫다」는 말은 뜻이 정해지지 않는다(연습문제 10).

**자료만으로는 둘을 가려 볼 수 없다.** 흩어짐은 자료로 추정할 수 있지만 치우침은 참값을 알아야 안다. 그래서 새 추정량은 참값을 정해 놓은 모의실험으로 시험한다.

**제곱은 우리가 고른 것이다.** 크게 벗어난 것을 무겁게 벌주겠다는 선택이고, 절댓값으로 재면 다른 답이 나온다(연습문제 9).

나누는 수를 고르는 일이 이 거래의 가장 깔끔한 보기다. 분산을 추정할 때 $n-1$ 로 나누면 치우치지 않지만, 정규모집단에서 참값에 가장 가까운 것은 $n+1$ 로 나눈 값이다. 6.3절 [분산의 추정](bessels.md)이 그 까닭을 밝힌다.

### 모형을 고를 때도 같은 거래를 한다

자료에 곡선을 맞출 때 너무 단순한 곡선은 참 관계를 담지 못해 치우치고(**과소적합**, underfitting), 너무 유연한 곡선은 우연한 잡음까지 따라가 흔들린다(**과적합**(overfitting), overfitting). 유연함을 올리면 편향은 줄고 분산은 는다. 능형회귀(ridge regression)와 라쏘는 정리 2 의 $\lambda$ 처럼 계수를 일부러 줄여 이 거래를 한다. 18.1절 [과적합과 편향–분산 트레이드오프](../../ch18/motivation/overfitting.md)가 여기서 이어진다. 이렇게 한쪽을 줄이면 다른 쪽이 느는 관계를 **편향–분산 트레이드오프**(bias–variance tradeoff)라 한다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
$\hat\theta$가 불편이고 $\mathrm{Var}(\hat\theta) = 0$이면 거의 확실하게 $\hat\theta = \theta$임을 증명하라.

</div>

??? success "풀이"
    $\mathrm{Var}(\hat\theta) = 0 \Rightarrow \hat\theta$는 퇴화되어 있다(거의 확실하게 상수이다). 이 상수를 $c$라 하자.

    불편성에 의해 $\mathbb{E}[\hat\theta] = \theta$이다. 그런데 $\mathbb{E}[c] = c$이므로 $c = \theta$이다.

    따라서 거의 확실하게 $\hat\theta = \theta$이다. $\square$

    뒤집어 읽으면, 불편추정량(unbiased estimator)의 분산이 $0$ 이 되는 것은 추정량이 참값 $\theta$ 자체와 같을 때뿐이다. 자료가 실제로 흔들리는 한 유한한 자료에서 그런 일은 대개 일어나지 않으므로, 불편추정량에게 어느 정도의 분산은 피할 수 없다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
**편향추정량의 평균제곱오차.** $\hat\theta$가 편향되어 있고 $\mathbb{E}[\hat\theta] = \theta + b/n$, $\mathrm{Var}(\hat\theta) = v/n$이다. 평균제곱오차와 그 점근 거동을 구하라.

</div>

??? success "풀이"
    $\mathrm{MSE} = \mathrm{Var} + \mathrm{Bias}^2 = v/n + b^2/n^2$.

    $n$이 크면 $\mathrm{MSE} \approx v/n + O(1/n^2)$이다. 분산이 지배하고 편향은 저차항으로만 기여한다.

    점근적 일치성: $\mathrm{MSE} \to 0 \Rightarrow \hat\theta \to \theta$가 $L^2$에서(평균제곱의 뜻으로), 따라서 확률수렴으로도 성립한다. 유한표본에서 편향이 있어도 추정량은 일치한다.

    **통찰:** $O(1/n)$ 편향은 점근적으로 "보이지 않는다". 잡음보다 빨리 사라지기 때문이다. (보통 $O(1/n)$ 편향을 갖는) [MLE](../../glossary.md#mle)가 편향이 있는데도 점근 효율성을 잃지 않는 까닭이 이것이다.

    $O(1)$ 편향(상수 추정량 $\hat\theta = c$처럼)을 갖는 추정량은 일치하지 않는다. 평균제곱오차의 편향 항이 줄지 않기 때문이다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
**점근적 불편성.** 점근적으로는 불편이지만 유한표본에서는 편향된 추정량을 정의하고 예를 들라.

</div>

??? success "풀이"
    **점근적으로 불편:** $n \to \infty$일 때 $\mathrm{Bias}(\hat\theta_n) \to 0$이다.

    **예:** $N(\mu, \sigma^2)$에서 $\sigma^2$의 MLE. 편향이 $-\sigma^2/n \to 0$이다. 유한한 $n$에서는 편향되어 있지만 $n$이 크면 그 크기가 사라진다.

    일치추정량(consistent estimator)이라고 해서 편향이 반드시 $0$ 으로 가는 것은 아니다. 기댓값은 드물게 나오는 큰 값에 끌려갈 수 있기 때문이다(확률 $1/n$ 로 $\theta + n$ 을, 나머지 경우에 $\theta$ 를 내는 추정량은 일치하지만 편향이 언제나 $1$ 이다). 반대 방향은 조건을 하나 더하면 성립한다. 점근적 불편성에 **분산이 $0$ 으로 간다**는 조건이 더해지면 $\mathrm{MSE} = \mathrm{Var} + \mathrm{Bias}^2 \to 0$ 이므로 체비쇼프 부등식에 의해 일치성이 따라 나온다(분산이 유계인 것만으로는 모자란다 — 연습문제 6 의 $\hat\theta = X_1$ 이 반례다).

    **왜 중요한가:** 점근적 불편성은 약한 조건이어서 "나쁜" 추정량도 점근적으로 불편인 경우가 많다. 의미 있는 점근적 보장을 얻으려면 올바른 속도의 점근정규성이라는 더 강한 조건이 필요하다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
$X_i \sim \mathrm{Uniform}(0, \theta)$가 i.i.d.이다. 두 추정량 $\hat\theta_1 = 2\bar X$와 $\hat\theta_2 = ((n+1)/n) X_{(n)}$을 생각하자. (a) 둘 다 불편인가? (b) 분산은? (c) 어느 쪽이 평균제곱오차가 더 작은가?

</div>

??? success "풀이"
    (a) $\mathbb{E}[X] = \theta/2$이므로 $\mathbb{E}[\hat\theta_1] = \theta$이다.

    $\mathbb{E}[X_{(n)}] = n\theta/(n+1)$이므로 $\mathbb{E}[\hat\theta_2] = ((n+1)/n) \cdot n\theta/(n+1) = \theta$이다.

    둘 다 불편이다. ✓

    (b) $\mathrm{Var}(\hat\theta_1) = 4 \mathrm{Var}(\bar X) = 4 \theta^2/(12n) = \theta^2/(3n)$.

    $\mathrm{Var}(X_{(n)}) = n\theta^2/[(n+1)^2(n+2)]$이므로 $\mathrm{Var}(\hat\theta_2) = \theta^2/[n(n+2)]$.

    (c) 둘 다 불편이므로 MSE = 분산이다. $\hat\theta_2$의 분산은 $\theta^2/[n(n+2)] = O(1/n^2)$이고 $\hat\theta_1$은 $\theta^2/(3n) = O(1/n)$이다.

    **모든 $n \ge 2$에서 $\hat\theta_2$의 평균제곱오차가 더 작으며, 줄어드는 속도도 $1/n$ 이 아니라 $1/n^2$ 으로 한 차수 빠르다.** 주목할 만한 예이다. (최댓값에 기반한) MLE 계열 추정량이 $\sqrt n$ 일치가 아니라 $n$ 일치이다. 균등분포(uniform distribution)의 끝점을 다룰 때는 표본 극단값이 표본평균보다 훨씬 많은 정보를 담는다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
**실용적인 축소 보기.** $n$명을 조사한 여론조사에서 $\hat p = X/n$을 얻었다. 어떤 목표값 $p_0$(예: 0.5)에 대해 축소추정량 $\hat p_{\text{shr}} = w \hat p + (1 - w) p_0$을 생각하자. (참 $p$가 $p_0$과 같다고 가정하고) 최적의 $w$를 구하라.

</div>

??? success "풀이"
    참 $p = p_0$이면 $\hat p_{\text{shr}}$의 편향은 $w p_0 + (1 - w) p_0 - p_0 = 0$이다. 분산은 $w^2 \mathrm{Var}(\hat p) = w^2 p_0(1 - p_0)/n$이다.

    MSE $= w^2 p_0(1-p_0)/n$이며 $w = 0$에서 최소가 된다(즉 언제나 $p_0$으로 추정한다).

    **더 현실적인 경우:** 참 $p$가 불확실하다($\mathbb{E}[p] = p_0$, $\mathrm{Var}(p) = \tau^2$인 확률변수). 편향의 제곱은 $(1 - w)^2(p - p_0)^2$이고, $\mathrm{Var}(\hat p) = p(1-p)/n$ 을 $p_0(1-p_0)/n$ 으로 근사하면 $p$에 대한 기대 평균제곱오차는 이렇게 된다.

    $w^2 p_0(1-p_0)/n + (1-w)^2 \tau^2$.

    최소화하면 $w^* = \tau^2/(\tau^2 + p_0(1-p_0)/n)$이다. $\tau^2$이 크면(사전 정보가 불확실하면) 1에 가까워 축소가 약해지고, $\tau^2$이 작으면(사전 정보가 확실하면) 0에 가까워 축소가 강해진다.

    $p_0$ 와 $\tau^2$ 을 안다고 두면 이것은 (선형) 베이즈 축소추정량이고, 여러 집단의 자료에서 $p_0$ 와 $\tau^2$ 을 추정해 넣으면 **경험적 베이즈** 축소추정량이 된다. 선거 여론조사 통합, 작은 실험이 많은 A/B 테스트, 제임스–스타인 계열의 다변량 축소에 쓰인다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
**분산과 일치성.** 편향이 0이지만 분산이 무한한 추정량의 예와, 분산은 유한하지만 일치하지 않는 추정량의 예를 각각 들라.

</div>

??? success "풀이"
    **편향 0, 분산 무한:** 위치모수가 $\mu$ 인 자유도 $2$ 의 $t$ 분포에서 $\hat\mu = X_1$. 자유도가 $1$ 보다 크므로 평균이 $\mu$ 로 존재해 편향은 $0$ 이지만, 자유도가 $2$ 이하이므로 분산은 무한이다(4.2절 [t 분포](../../ch04/continuous_distributions/student_t.md) 정리 2). 코시분포($t_1$)의 $X_1$ 은 예가 되지 못한다 — 평균이 정의되지 않으니 편향부터 정의되지 않는다(중앙값만 $\mu$ 다).

    **분산 유한, 일치하지 않음:** i.i.d. $X_i \sim N(\theta, 1)$에서 $\theta$를 추정할 때 $\hat\theta = X_1$. 언제나 관측값 하나만 사용한다. 모든 $n$에 대해 분산이 1이고 0으로 가지 않는다. 따라서 일치하지 않는다($\hat\theta$가 $\theta$로 확률수렴하지 않는다).

    **교훈:** 일치성을 가지려면 추정량이 커지는 표본크기를 "활용"해야 한다. $\hat\theta = X_1$은 $n$과 무관하게 첫 관측값을 제외한 모든 것을 무시한다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
정칙화(능형회귀)가 편향–분산 트레이드오프를 어떻게 조절하는지 설명하라. 벌점 $\lambda$가 0에서 $\infty$로 갈 때 편향과 분산의 극한을 적어라.

</div>

??? success "풀이"
    능형 추정량은

    $$
    \hat{\boldsymbol\beta}_\lambda = (X^\top X+\lambda I)^{-1}X^\top\mathbf{y}
    $$

    이다. $X^\top X = \sum_j d_j^2\mathbf{v}_j\mathbf{v}_j^\top$(고유분해)로 쓰면 각 방향의 계수가

    $$
    \frac{d_j^2}{d_j^2+\lambda}
    $$

    배로 **축소**된다. 설명변수(explanatory variable)의 산포가 작은 방향($d_j$가 작은 방향)일수록 강하게 눌린다.

    **편향.**

    $$
    E[\hat{\boldsymbol\beta}_\lambda] = (X^\top X+\lambda I)^{-1}X^\top X\boldsymbol\beta
    $$

    이므로 $\lambda>0$이면 편향이 있고, $\lambda$와 함께 커진다.

    **분산.**

    $$
    \operatorname{Var}(\hat{\boldsymbol\beta}_\lambda) = \sigma^2(X^\top X+\lambda I)^{-1}X^\top X(X^\top X+\lambda I)^{-1}
    $$

    각 방향의 분산이 $\sigma^2 d_j^2/(d_j^2+\lambda)^2$로 $\lambda$와 함께 **줄어든다.**

    **극한.**

    | $\lambda$ | 편향 | 분산 | 추정량 |
    |---|---|---|---|
    | $0$ | 0 | 최대 | 최소제곱 |
    | $\infty$ | 최대($-\boldsymbol\beta$) | 0 | $\mathbf{0}$ |

    **핵심 결과.** $X^\top X$ 가 가역이면(모든 $d_j > 0$) 능형의 평균제곱오차가 최소제곱보다 작아지는 $\lambda>0$ 이 **반드시 존재한다.** 논증은 한 스텝이다. $\gamma_j = \mathbf{v}_j^\top\boldsymbol\beta$ 라 두면 위의 두 식에서

    $$
    \text{MSE}(\lambda) = E\bigl\|\hat{\boldsymbol\beta}_\lambda - \boldsymbol\beta\bigr\|^2 = \sum_j \frac{\sigma^2 d_j^2 + \lambda^2\gamma_j^2}{(d_j^2+\lambda)^2}
    $$

    이고, $\lambda = 0$ 에서 편향제곱 항의 도함수는 $0$ 이지만 분산 항의 도함수는 $-2\sigma^2\sum_j d_j^{-4} < 0$ 이다. 그러므로 $\lambda$ 를 $0$ 에서 조금 올리면 MSE 가 반드시 준다 — 정리 2 의 「처음 조금은 언제나 이득」과 같은 구조다. 즉 $\lambda=0$이 결코 최적이 아니다. 다중공선성(multicollinearity)이 있어 $d_j$가 작은 방향이 존재하면 이득이 특히 크다.

    **$\lambda$를 어떻게 고르는가.** 교차검증이 표준이다. 유효 자유도

    $$
    \text{df}(\lambda) = \sum_j \frac{d_j^2}{d_j^2+\lambda}
    $$

    를 복잡도의 척도로 삼으면, $\lambda$를 바꾸는 것이 모형 복잡도를 **연속적으로** 조절하는 일임이 분명해진다. 변수를 넣고 빼는 이산적 선택보다 부드럽고 안정적이다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
예측모형에서 말하는 **편향–분산 분해**는 추정량의 분해와 무엇이 다른가? 예측오차를

$$
E\left[\left(Y-\hat f(x_0)\right)^2\right] = \sigma^2 + \operatorname{Bias}^2\{\hat f(x_0)\} + \operatorname{Var}\{\hat f(x_0)\}
$$

로 분해하고 각 항을 해석하라.

</div>

??? success "풀이"
    참 관계를 $Y = f(x)+\varepsilon$, $E[\varepsilon]=0$, $\operatorname{Var}(\varepsilon)=\sigma^2$이라 하자. 새 관측 $Y_0 = f(x_0)+\varepsilon_0$을 예측한다.

    $\varepsilon_0$이 훈련자료와 독립이므로

    $$
    E\left[(Y_0-\hat f(x_0))^2\right] = \underbrace{\sigma^2}_{\text{줄일 수 없음}} + E\left[\left(f(x_0)-\hat f(x_0)\right)^2\right]
    $$

    이고, 둘째 항에 추정량의 분해를 적용하면 편향 제곱과 분산이 나온다. $\square$

    **추정량 분해와의 차이.**

    | | 추정량의 MSE | 예측오차 |
    |---|---|---|
    | 항 | 편향$^2$ + 분산 | **$\sigma^2$** + 편향$^2$ + 분산 |
    | 목표 | 고정된 모수 $\theta$ | 확률변수 $Y_0$ |
    | 하한 | 0에 접근 가능 | $\sigma^2$ 아래로 못 감 |

    **$\sigma^2$가 추가된 것이 핵심**이다. 모형이 아무리 완벽해도($\hat f = f$) 예측오차가 $\sigma^2$ 아래로 내려가지 않는다. 이를 **줄일 수 없는 오차**라 하며, 예측 성능의 상한이 자료 자체에 의해 정해져 있다는 뜻이다.

    **실무적 함의.**

    - 예측 $R^2$이 0.6에 머문다고 모형이 나쁜 것이 아니다. $\sigma^2$이 크면 그것이 최선일 수 있다.
    - 훈련오차는 $\sigma^2$보다 작아질 수 있다(잡음까지 맞추므로). 다만 그것만으로 과적합이라 할 수는 없다 — 과적합이 없는 최소제곱에서도 기대 훈련오차가 $\sigma^2(1-p/n)$으로($p$ 는 절편(intercept)을 포함한 계수의 개수, $E[SSE] = (n-p)\sigma^2$ 이므로) $\sigma^2$보다 작다. **과적합의 표지는 훈련오차와 예측오차의 간격이 벌어지는 것이다.**
    - 모형 복잡도를 올리면 편향은 줄고 분산은 는다. 그 합이 최소가 되는 지점이 최적 복잡도이며, 교차검증(cross-validation)이 찾는 것이 바로 그 지점이다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff hard" title="어려움"></span>
평균제곱오차는 **제곱** 손실을 전제한다. 절대오차 손실이나 비대칭 손실을 쓰면 최적 추정량이 어떻게 달라지는지 정리하라.

</div>

??? success "풀이"
    손실함수 $L(\theta,a)$에 대해 위험 $R = E[L(\theta,\hat\theta)]$을 최소로 하는 추정량은 손실의 모양이 정한다. 베이즈 관점에서 사후분포(posterior distribution)를 $\pi(\theta\mid x)$라 하면 다음이 성립한다.

    | 손실함수 | 최적 추정값 |
    |---|---|
    | 제곱오차 $(\theta-a)^2$ | 사후**평균** |
    | 절대오차 $\lvert \theta-a\rvert$ | 사후**중앙값** |
    | 0-1 손실 | 사후**최빈값**(MAP) |
    | 비대칭 선형(핀볼) $\rho_\tau$ | 사후 **$\tau$ 분위수** |

    **비대칭 손실의 예.** 재고를 과소 예측하면(품절) 손실이 크고 과대 예측하면(재고 비용) 손실이 작다고 하자.

    $$
    L(\theta,a) = \begin{cases} c_u(\theta-a) & a < \theta \ (\text{과소}) \\ c_o(a-\theta) & a \ge \theta\ (\text{과대})\end{cases}
    $$

    이 손실을 최소로 하는 것은 $\tau = c_u/(c_u+c_o)$ 분위수다. 품절 비용이 재고 비용의 4배면 $\tau=0.8$, 즉 **$0.8$ 분위수**(quantile, 제$80$ 백분위수)를 예측값으로 삼아야 한다. 신문팔이 문제의 고전적인 해다.

    **함의.**

    - **평균제곱오차로 추정량을 평가하는 것이 언제나 옳지는 않다.** 손실이 비대칭이거나 꼬리가 두꺼우면 다른 기준이 필요하다.
    - 왜도(skewness)가 큰(비대칭인) 분포에서는 평균·중앙값·최빈값이 크게 다르므로 **어떤 손실을 쓰느냐가 답을 바꾼다.**
    - 분위수회귀가 핀볼 손실을 쓰는 것이 정확히 이 구조이며, 여러 $\tau$에 대해 적합하면 조건부 분포 전체를 그릴 수 있다.

    **실무에서 놓치기 쉬운 점.** 모형의 손실함수(훈련에 쓰는 것)와 의사결정의 손실함수(실제로 치르는 비용)가 다를 수 있다. 제곱오차로 훈련한 모형의 예측을 비대칭 비용 상황에 그대로 쓰면 체계적으로 손해를 본다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
$\text{MSE}(\hat\theta)$는 $\theta$의 함수이므로 두 추정량의 MSE 곡선이 **교차**할 수 있다. 이때 어느 쪽을 고를지 정하는 기준 두 가지를 설명하라.

</div>

??? success "풀이"
    **상황.** 예컨대 축소추정량 $\hat p_{\text{shr}} = w\hat p+(1-w)0.5$는 $p$가 0.5 근처면 MLE보다 낫고 0이나 1 근처면 나쁘다. 두 MSE 곡선이 교차한다. **어느 쪽도 다른 쪽을 지배하지 않는다.**

    **기준 1 — 최소최대(minimax).** 최악의 경우를 가장 좋게 만든다.

    $$
    \hat\theta_{\text{minimax}} = \arg\min_{\hat\theta}\ \max_\theta R(\theta,\hat\theta)
    $$

    - **장점**: $\theta$에 대한 사전 정보가 전혀 없어도 쓸 수 있다. 보장이 명확하다.
    - **단점**: 지나치게 비관적이다. 있을 법하지 않은 최악의 $\theta$에 맞추느라 평범한 경우의 성능을 희생한다.
    - **예**: 이항 비율의 최소최대 추정량은 $(X+\sqrt n/2)/(n+\sqrt n)$으로, 상수 MSE를 갖는다. $0.5$ 쪽으로 축소한 추정량이므로 MLE보다 $p$가 0.5 근처일 때 낫고 경계에서 나쁘다.

    **기준 2 — 베이즈 위험.** $\theta$에 사전분포(prior distribution) $\pi$를 두고 평균 위험을 최소로 한다.

    $$
    \hat\theta_{\text{베이즈}} = \arg\min_{\hat\theta}\int R(\theta,\hat\theta)\,\pi(\theta)\,d\theta
    $$

    - **장점**: $\theta$가 어디에 있을 법한지에 대한 정보를 쓸 수 있다. 실무에서는 대개 그런 정보가 있다.
    - **단점**: 사전분포를 정해야 하고, 그 선택이 결과를 좌우한다.
    - **연결**: 최소최대 추정량은 대개 **가장 불리한 사전분포**에 대한 베이즈 추정량이다. 둘이 무관한 개념이 아니다.

    **실무적 절충.** 관심 있는 $\theta$ 범위를 정하고 그 안에서 MSE 곡선을 비교하는 것이 가장 흔하다. "우리 응용에서 $p$는 0.01에서 0.10 사이"라는 정보가 있으면 그 구간의 평균 MSE나 최대 MSE로 고르면 된다. 이는 제한된 범위의 최소최대 또는 절단 사전분포의 베이즈에 해당한다.

---

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff hard" title="어려움"></span>
평균제곱오차는 추정량이 **제곱 적분 가능**해야 정의된다. 그렇지 않은 경우가 실제로 있는가? 그때는 무엇으로 성능을 재는가?

</div>

??? success "풀이"
    **있다.** 몇 가지 예를 든다.

    **(1) 코시분포의 표본평균.** $\bar X$ 가 다시 같은 코시분포를 따르므로 2차 적률은커녕 1차 적률도 없다. 제곱오차는 음이 아니라 기댓값이 $+\infty$ 로 정해지므로 MSE 가 무한이다.

    **(2) 비의 추정.** $\hat\theta = \hat a/\hat b$에서 $\hat b$가 0 근처의 값을 양의 확률로 가지면 $E[\hat\theta^2]=\infty$가 된다. 도구변수 추정량, 약한 도구가 있는 2단계 최소제곱, 포획–재포획의 $\hat N = Mn/m$(6.1절 [가능도와 최대가능도추정](../mle/likelihood.md) — 재포획된 표지 개체 수 $m$ 이 $0$ 일 수 있다)이 모두 이 구조다.

    **(3) 지수분포(exponential distribution)의 $1/\bar X$.** $n=1$이면 $E[1/X] = \infty$다. $n = 2$이면 평균 $E[1/\bar X]$는 유한하지만 $E[1/\bar X^2] = \infty$라 MSE가 무한이다. $\bar X$가 형상모수 $n$인 감마분포를 따르므로 $E[\bar X^{-2}]$는 $n \ge 3$이라야 유한하다.

    **(4) 혼합모형의 성분 모수.** 성분이 거의 비어 있으면 그 성분의 모수 추정값이 발산할 수 있다.

    **대안 척도.**

    - **평균 절대오차** $E|\hat\theta-\theta|$. 1차 적률만 있으면 된다. 코시의 표본평균에는 여전히 쓸 수 없지만 중앙값에는 쓸 수 있다.
    - **분위수 기반 척도.** 오차의 중앙값 절대편차나 사분위수(quartile) 범위. **적률이 전혀 필요 없다**는 것이 최대 장점이다.
    - **집중확률.** $P(|\hat\theta-\theta| < \varepsilon)$. "참값 근처에 있을 확률"로, 해석이 직관적이고 언제나 정의된다.
    - **절단 MSE.** $E[\min\{(\hat\theta-\theta)^2, c\}]$. 극단적인 실패에 상한을 두어 유한하게 만든다.

    **모의실험에서의 주의.** MSE가 무한한 추정량을 모의실험으로 평가하면 **표본 MSE가 반복 횟수와 함께 계속 커진다.** 안정되지 않는 것이 정상이며, 이를 보고 "반복이 부족하다"고 판단해 $B$를 늘리면 값이 더 커질 뿐이다. 이럴 때는 오차의 **중앙값**과 **분위수**를 보고해야 하고, 극단적인 실패가 몇 번 일어났는지도 함께 적어야 한다.

---

## 정리하며

**누가 더 잘 쏘는가?** 한가운데에서 떨어진 거리의 제곱을 평균해 보아야 안다. 그 값은 흩어진 정도에 치우친 정도의 제곱을 더한 것이다. 표준편차 $3\,\text{cm}$ 로 흩어지는 사람보다 $1\,\text{cm}$ 치우쳤어도 표준편차 $1\,\text{cm}$ 로 모이는 사람이 더 가깝다($9$ 대 $2$).

**치우치지 않은 쪽을 언제나 골라야 하는가?** 아니다. $\mu = 1$, $\sigma = 1$, $n = 4$ 일 때 표본평균을 $0.8$ 배로 줄이면 치우치기는 해도 평균제곱오차가 $0.25$ 에서 $0.20$ 으로 내려간다. 다만 얼마나 줄여야 좋은지는 모르는 참값에 달려 있다.

- 평균제곱오차는 분산과 편향의 제곱을 더한 것이다. 이 식은 분산이 유한한 모든 추정량에서 성립한다.
- 불편성은 추정량의 한 가지 성질이지 목표가 아니다.
- 표본을 키우면 흩어짐은 줄지만, 치우침은 저절로 줄지 않을 수도 있다.

다음 쪽 **[평균의 추정](sample_mean.md)**으로 넘어간다. 치우치지 않는 추정량인 $\bar X$ 를 놓고, 자료를 얼마나 모아야 참값을 믿을 만하게 알 수 있는지를 따진다.
