# 베르누이분포의 최대가능도

## 개요

동전을 $n$ 번 던져 앞면이 $k$ 번 나왔다. 앞면이 나올 확률을 얼마로 추정하겠는가? 누구나 $k/n$ 이라고 답한다. 하지만 「당연해 보인다」는 말은 까닭이 되지 못한다.

**$k/n$ 이 정말 가장 그럴듯한 값인가?** 1절에서 자료를 가장 그럴듯하게 만드는 확률을 찾아 증명하고, 2절에서 그림으로 확인한다.

---

## 1. 가능도를 세운다

처음에 나온 동전을 식으로 옮긴다. 관측은 $0$ 아니면 $1$ 인 수 $n$ 개다.

$$
x_1, \ldots, x_n, \qquad x_i \in \{0, 1\}
$$

이들이 성공확률 $p$ 인 베르누이분포에서 **독립으로** 나왔다고 본다. 베르누이에는 편리한 점이 하나 있다. 두 경우의 확률을 **한 줄로** 적을 수 있다.

$$
P(X = x;\, p) = p^{x}(1-p)^{1-x}
$$

$x = 1$ 이면 $p$ 가 되고 $x = 0$ 이면 $1-p$ 가 된다. 지수가 스위치 노릇을 해서 경우를 나누지 않아도 된다.

독립이므로 $n$ 개의 결합확률은 곱이고, 이것을 **$p$ 의 함수로 읽은 것**이 가능도다.

$$
L(p) = \prod_{i=1}^{n} p^{x_i}(1-p)^{1-x_i}
$$

곱은 다루기 번거롭다. 로그를 취하면 합이 되고, 로그가 증가함수이므로 **최대점은 옮겨 가지 않는다.**

$$
\ell(p) = \sum_{i=1}^{n}\Bigl[\, x_i \log p + (1-x_i)\log(1-p) \,\Bigr]
$$

대괄호를 빠뜨리지 말 것. **두 항이 모두 합 안에 있다.** 부호를 뒤집은 것을 **비용함수**라 부른다.

$$
J(p) = -\sum_{i=1}^{n}\Bigl[\, x_i \log p + (1-x_i)\log(1-p) \,\Bigr]
$$

셋은 같은 것을 다르게 쓴 것뿐이라, 어느 것을 건드려도 답은 같다.

$$
\operatorname*{argmax}_{p} L
\quad\Longleftrightarrow\quad
\operatorname*{argmax}_{p} \ell
\quad\Longleftrightarrow\quad
\operatorname*{argmin}_{p} J
$$

!!! note "교차엔트로피와의 연결"
    비용함수 $J(p)$는 로지스틱 회귀(logistic regression)와 신경망에서 쓰는 **이진 교차엔트로피 손실**과 정확히 같다. 베르누이분포의 최대가능도가 교차엔트로피 기반 학습의 이론적 토대이다.

남은 일은 $\ell$ 을 최대로 만드는 $p$ 를 찾는 것뿐이다.

<div class="thmbox" markdown>

### 정리 1. 베르누이분포의 최대가능도추정량 { .thm }

$x_1, \ldots, x_n \overset{\text{iid}}{\sim} B(p)$ 에 대해 로그가능도를 최대화하는 값은 **표본비율**이다.

$$
\hat p = \frac{1}{n}\sum_{i=1}^{n} x_i = \bar x
$$

이것은 유일한 최대점이며, $0 < \bar x < 1$ 이면 내부점이다.

</div>

??? proof "증명"

    로그가능도를 성공 횟수 $s = \sum_i x_i$ 로 묶어 적으면

    $$
    \ell(p) = s\log p + (n - s)\log(1-p)
    $$

    다. 미분해 0 으로 둔다.

    $$
    \ell'(p) = \frac{s}{p} - \frac{n-s}{1-p} = 0
    \quad\Longrightarrow\quad
    s(1-p) = (n-s)p
    \quad\Longrightarrow\quad
    p = \frac{s}{n}
    $$

    **$p$ 가 분모에서 빠져나와 한 번에 풀린다.** 이것이 유일한 정류점이다.

    최대점임을 확인한다. 두 번 미분하면

    $$
    \ell''(p) = -\frac{s}{p^2} - \frac{n-s}{(1-p)^2} < 0
    $$

    로 $0 < p < 1$ 에서 **언제나 음수**다. 곧 $\ell$ 이 **엄격 오목**이므로 정류점이 유일한 최대점이다. $\square$

    **$s = 0$ 이거나 $s = n$ 이면 최대점이 경계에 있다.** 그때 $\ell$ 은 단조이고 $\hat p = 0$ 또는 $1$ 이 되는데, 미분으로는 잡히지 않으므로 따로 보아야 한다. 추정값이 경계에 붙는 이 현상이 뒤에 올 8장의 왈드 구간 붕괴([p의 신뢰구간](../../ch08/one_sample_intervals/ci_p.md) 정리 1)와 같은 뿌리를 갖는다.

    **[MLE](../../glossary.md#mle) 가 표본비율이라는 결과는 뜻밖이 아니다.** 그러나 개요에서 말했듯 둘이 일치한다는 것은 증명해야 아는 일이었고, 위의 계산이 그 증명이다.

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 사례 $170$ 건이 정한 수

$2020$ 년 겨울, 세상이 기다리던 수 하나가 **베르누이 모수 하나**에서 나왔다.

$11$ 월에 결과가 발표된 코로나 백신 시험에는 참가자가 $4$ 만 명 가까이 있었다. 그런데
효능을 정한 것은 그 $4$ 만 명이 아니라 **확진 $170$ 건**이다. 둘째 접종 뒤 이레가 지나
발생한 확진이 백신군에서 $8$ 건, 위약군에서 $162$ 건이었다.

왜 사람 수가 아니라 사례 수인가. 배정이 반반이고 백신이 없다면 확진자 한 명이 백신군에서
나올 확률은 $1/2$ 다. 백신이 감염 위험을 $1 - \mathrm{VE}$ 배로 낮춘다면 그 확률은

$$
\theta = \frac{1 - \mathrm{VE}}{2 - \mathrm{VE}}, \qquad\text{뒤집으면}\qquad
\mathrm{VE} = 1 - \frac{\theta}{1 - \theta}
$$

가 된다. **확진자 한 명 한 명이 동전 한 번**이고, 모수는 $\theta$ 하나다. 정리 1 이
$\hat\theta = s/n$ 을 주고, MLE 의 불변성이 $\widehat{\mathrm{VE}}$ 를 그 함수로 준다.

![베르누이 가능도, 불변성으로 옮겨 간 구간, 사례 수에 따른 구간의 아래끝](img/vaccine_efficacy.png)

- **①** $\hat\theta = 8/170 = 0.0471$ 이고 클로퍼–피어슨 $95\%$ 구간이
  $[0.0205,\ 0.0906]$ 이다. 가능도의 꼭대기가 그 자리다.
- **②** 그 구간을 $\mathrm{VE} = 1 - \theta/(1-\theta)$ 로 **그대로 밀어 넣으면**
  효능 $95.1\%$, 구간 $[90.0\%,\ 97.9\%]$ 가 나온다. 논문이 보고한 값은 $95.0\%$ 와
  신용구간 $[90.3\%,\ 97.6\%]$ 다 — 베이즈 베타–이항 모형으로 구한 값인데도 **거의
  같은 자리**다. 「$95\%$ 효능」이라는 그 유명한 수는 $8/170$ 하나를 옮겨 적은 것이다.
- **③** 왜 하필 $170$ 건인가. 백신군 비율이 같다고 두고 사례 수만 바꾸면, 효능 구간의
  아래끝이 사례 $40$ 건에서 $79.6\%$, $80$ 건에서 $86.0\%$, $170$ 건에서 $90.0\%$,
  $340$ 건에서 $91.9\%$ 다. 시험이 판정에 쓴 양은 **「효능이 $30\%$ 를 넘을 확률」**
  이었으니, 효능이 정말 이만큼 높다면 사례 몇십 건만으로도 그 기준은 훌쩍 넘는다. 사례가
  더 모이기를 기다린 것은 그 이상의 **정밀도**를 위해서다.

그래서 시험 설계는 사람 수가 아니라 **사례 수**로 멈추는 시점을 정한다. 모이는 속도는
유행이 정하고, 모수의 정밀도는 모인 건수가 정한다. **$4$ 만 명을 모집하고도 분석은
$170$ 번의 동전던지기 위에 서 있었던 것이다.**

_확인한 곳 — F. P. Polack 외, "Safety and Efficacy of the BNT162b2 mRNA Covid-19
Vaccine", 『New England Journal of Medicine』 $383$ 권 $2603$–$2615$ 쪽($2020$). 둘째
접종 뒤 이레가 지나 발생한 확진이 백신군 $8$ 건·위약군 $162$ 건이고 효능이 $95\%$
(신용구간 $90.3$–$97.6$)라는 것, 그 구간과 「효능이 $30\%$ 를 넘을 확률」을 **베이즈
베타–이항 모형**으로 구했다는 것을 확인했다. 그림의 수는 모두 그 $8$ 과 $162$ 에서
직접 계산한 값이며, 논문의 베이즈 계산을 다시 한 것이 아니라 클로퍼–피어슨 구간을
옮긴 것이다_

</div>

---

## 2. 로그가능도 곡선 그려 보기

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 베르누이 로그가능도와 MLE. 참값 $p = 0.7$인 동전을 $n = 100$번 던진 자료로, $[0.01, 0.99]$를 $100$점으로 나눈 격자 위에서 로그가능도를 잰다. 앞면은 $74$번 나왔다.

**(1)** 비용함수 $J(p)$를 최소로 만드는 $p$를 구하고, 그 최솟값을 $n$으로 나눈 $J(\hat p)/n$이 **무엇과 같은지** 밝히시오.

**(2)** 격자가 고른 값은 $0.7425$이고 최대 로그가능도는 $-57.3074$다. (1)의 답과 어긋나는 양을 미리 계산하고 확인하시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** $k = \sum_i x_i = 74$라 두면

    $$
    J(p) = -\left[k\log p + (n-k)\log(1-p)\right]
    $$

    이고 미분해 $0$으로 두면

    $$
    J'(p) = -\frac{k}{p} + \frac{n-k}{1-p} = 0
    \;\Longrightarrow\;
    k(1-p) = (n-k)p
    \;\Longrightarrow\;
    \hat p = \frac{k}{n} = \frac{74}{100} = 0.74
    $$

    이다. 한 번 더 미분하면

    $$
    J''(p) = \frac{k}{p^2} + \frac{n-k}{(1-p)^2} > 0
    $$

    이 $(0,1)$ 전체에서 성립하므로 $J$가 엄밀히 **볼록**이고 정류점이 유일한 전역 최소다. 가능도 쪽에서 보면 $\ell = -J$가 엄밀히 오목이라는 같은 말이다.

    **최솟값이 무엇인가.** $\hat p = k/n$을 넣으면 $k = n\hat p$이므로

    $$
    \frac{J(\hat p)}{n}
    = -\left[\hat p\log\hat p + (1-\hat p)\log(1-\hat p)\right]
    = H(\hat p)
    $$

    곧 **관측 하나당 비용의 바닥이 $\text{Bernoulli}(\hat p)$의 엔트로피**다. $\hat p = 0.74$에서

    $$
    H(0.74) = -0.74\log 0.74 - 0.26\log 0.26 = 0.5731\ \text{내트}
    $$

    이므로 $J(\hat p) = 57.3057$, $\ell(\hat p) = -57.3057$이다.

    이것이 교차엔트로피 손실을 쓸 때 꼭 알아 두어야 할 사실이다. **손실은 아무리 잘 맞춰도 $0$으로 내려가지 않는다.** 바닥은 자료 자체의 엔트로피이며, 모든 관측에 공통의 $p$ 하나를 쓰는 한 그보다 낮은 값은 나올 수 없다. 설명변수를 쓰는 모형(로지스틱 회귀)이 이 바닥보다 낮은 손실을 낸다면 그 차이가 설명변수가 벌어 준 몫이다. 결정론적인 자료($\hat p = 0$ 또는 $1$)일 때만 $H = 0$이 되어 손실이 $0$에 닿는다.

    **불일치의 예고.** 격자 간격이 $(0.99 - 0.01)/99 = 0.0098990$이고 $(0.74 - 0.01)/0.0098990 = 73.745$가 정수가 아니므로 $0.74$는 격자에 **없다.** 가장 가까운 격자점은 $j = 74$인 $0.7425253$이고, $\lvert\ell''(\hat p)\rvert = n/(\hat p(1-\hat p)) = 519.75$이므로 로그가능도가

    $$
    \tfrac12 \times 519.75 \times (0.7425253 - 0.74)^2 = 0.00166
    $$

    만큼 낮게 나와야 한다. 곧 $-57.3057 - 0.0017 = -57.3074$다. **출력에 찍힌 값과 같다.**

    **(2) 수치적으로.**

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 같은 결과가 다시 나오도록 난수 시드를 고정한다.
    seed = 1
    np.random.seed(seed)

    # 앞면 확률과 던지는 횟수를 정한다.
    p = 0.7
    n_samples = 100

    def load_data():
        """
        Simulate coin flips based on a binomial distribution.

        Returns:
        - numpy array: Array of coin flips (1 for heads, 0 for tails).
        """
        return np.random.binomial(n=1, p=p, size=(n_samples,))  # Shape (100,)

    def compute_prob(coin, p):
        """
        Compute the probability of a single coin flip outcome.

        Parameters:
        - coin: Outcome of the coin flip (1 for heads, 0 for tails).
        - p: Probability of heads.

        Returns:
        - float: Probability of observing the outcome.
        """
        return p**coin * (1 - p)**(1 - coin)

    def compute_log_prob(coin, p):
        """
        Compute the log-probability of a single coin flip outcome.

        Parameters:
        - coin: Outcome of the coin flip (1 for heads, 0 for tails).
        - p: Probability of heads.

        Returns:
        - float: Log-probability of observing the outcome.
        """
        return coin * np.log(p) + (1 - coin) * np.log(1 - p)

    def compute_likelihood(coins, p):
        """
        Compute the joint probability of all coin flips for a given probability.

        Parameters:
        - coins: Array of coin flip outcomes.
        - p: Probability of heads.

        Returns:
        - float: Joint probability of observing all outcomes.
        """
        joint_prob = 1.0
        for coin in coins:
            joint_prob *= compute_prob(coin, p)
        return joint_prob

    def compute_log_likelihood(coins, p):
        """
        Compute the log-likelihood of all coin flips for a given probability.

        Parameters:
        - coins: Array of coin flip outcomes.
        - p: Probability of heads.

        Returns:
        - float: Log-likelihood of observing all outcomes.
        """
        log_joint_prob = 0.0
        for coin in coins:
            log_joint_prob += compute_log_prob(coin, p)
        return log_joint_prob

    # 동전을 n번 던진다. 참 p 는 우리가 모르는 값이라고 둔다.
    coins = load_data()

    # p 후보를 격자로 늘어놓는다. 이 중 로그가능도가 가장 큰 것을 고른다.
    ps = np.linspace(0.01, 0.99, 100)

    # 후보마다 로그가능도를 계산한다.
    log_likelihood_list = [compute_log_likelihood(coins, p) for p in ps]
    log_likelihood = np.array(log_likelihood_list)

    # 로그가능도가 가장 큰 후보가 최대가능도추정값이다.
    idx = np.argmax(log_likelihood)
    mle_p = ps[idx]
    log_likelihood_max = log_likelihood[idx]
    print(f"MLE index: {idx}")
    print(f"MLE probability (p): {mle_p:.4f}")
    print(f"Max log-likelihood: {log_likelihood_max:.4f}\n")

    # 로그가능도 곡선을 그리고 최댓값 자리를 표시한다.
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(ps, log_likelihood, label="Log-likelihood")
    ax.plot([mle_p, mle_p], [0, log_likelihood_max], '--or', label="MLE")
    ax.legend(loc="lower right")

    # 축 이름과 범례를 다듬는다.
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_position("zero")
    ax.spines['left'].set_position("zero")
    ax.set_xlabel("Probability (p)")
    ax.set_ylabel("Log-likelihood")
    plt.show()

    # (1) 에서 따진 것을 확인한다.
    k = coins.sum()
    n = len(coins)
    p_exact = k / n
    exact_ll = k * np.log(p_exact) + (n - k) * np.log(1 - p_exact)
    entropy = -(p_exact * np.log(p_exact) + (1 - p_exact) * np.log(1 - p_exact))
    step = ps[1] - ps[0]

    print(f"k = {k},  n = {n},  해석적 p-hat = k/n = {p_exact}")
    print(f"격자 간격 = {step:.7f},  (0.74 - 0.01)/간격 = {(0.74 - 0.01) / step:.3f}")
    print(f"해석적 l(p-hat) = {exact_ll:.6f}")
    print(f"격자   l({mle_p:.7f}) = {log_likelihood_max:.6f}")
    print(f"불일치 = {exact_ll - log_likelihood_max:.6f}   "
          f"(예측 {0.5 * n / (p_exact * (1 - p_exact)) * (mle_p - p_exact)**2:.6f})")
    print(f"J(p-hat)/n = {-exact_ll / n:.7f},  H(p-hat) = {entropy:.7f}")

    # 가능도를 곱으로 그대로 계산해도 로그를 취하면 같은 값이 나온다.
    raw = compute_likelihood(coins, p_exact)
    print(f"곱으로 계산한 L(p-hat) = {raw:.6e},  log = {np.log(raw):.6f}")
    ```

    출력:

    ```
    MLE index: 74
    MLE probability (p): 0.7425
    Max log-likelihood: -57.3074

    k = 74,  n = 100,  해석적 p-hat = k/n = 0.74
    격자 간격 = 0.0098990,  (0.74 - 0.01)/간격 = 73.745
    해석적 l(p-hat) = -57.305692
    격자   l(0.7425253) = -57.307356
    불일치 = 0.001664   (예측 0.001657)
    J(p-hat)/n = 0.5730569,  H(p-hat) = 0.5730569
    곱으로 계산한 L(p-hat) = 1.295550e-25,  log = -57.305692
    ```

    ![베르누이분포의 MLE](./img/mle_bernoulli_70.png)

    **세 가지가 모두 맞는다.**

    첫째, $J(\hat p)/n = 0.5730569$와 $H(\hat p) = 0.5730569$가 소수 일곱째 자리까지 같다. (1)에서 유도한 **"교차엔트로피 손실의 바닥은 경험분포의 엔트로피"**가 수로 확인되었다.

    둘째, 격자와 해석적 답의 불일치가 $0.001664$인데 포물선 근사로 예고한 $0.001657$과 유효숫자 셋째 자리까지($0.00166$) 맞는다. 남는 $7\times10^{-6}$은 포물선이 근사일 뿐이라서 생기는 삼차 이상의 항이다. **격자 탐색이 $0.7425$를 준 것은 $0.74$가 격자에 없기 때문**이며, $(0.74-0.01)/0.0098990 = 73.745$가 정수가 아니라는 것이 그 전부다.

    셋째, 가능도를 $100$개의 곱으로 그대로 계산한 $1.2956\times10^{-25}$에 로그를 취하면 $-57.305692$로 로그가능도와 정확히 같다. $n = 100$에서는 아직 언더플로가 없어 두 길이 같은 답을 준다. 그러나 이 값이 이미 $10^{-25}$인 데서 보듯, $n$ 을 열 배로 늘리면 $10^{-250}$ 자리가 되고 그 뒤로는 곱 쪽이 무너진다. `compute_likelihood`와 `compute_log_likelihood`를 나란히 정의해 둔 까닭이 이것이다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
동전을 20번 던져 앞면 13번, 뒷면 7번이 나왔다. 로그가능도함수를 쓰고 MLE $\hat{p}$를 해석적으로 구하라.

</div>

??? success "풀이"
    $n = 20$번 중 $k = 13$번이 앞면이라 하자. 로그가능도는 이렇게 된다.

    $$
    \ell(p) = k \log p + (n-k) \log(1-p) = 13\log p + 7\log(1-p)
    $$

    도함수를 0으로 두면 이렇게 된다.

    $$
    \frac{d\ell}{dp} = \frac{13}{p} - \frac{7}{1-p} = 0
    $$

    $$
    13(1-p) = 7p \implies 13 - 13p = 7p \implies 13 = 20p \implies \hat{p} = \frac{13}{20} = 0.65
    $$

    2계도함수가 $-13/p^2 - 7/(1-p)^2 < 0$이므로 최댓값임이 확인된다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
베르누이의 MLE에서 표본크기나 관측된 자료와 무관하게 언제나 $\hat{p} = \bar{x}$(표본비율)이 MLE임을 보여라.

</div>

??? success "풀이"
    $k = \sum x_i$번 성공한 $n$번의 독립 베르누이 시행(Bernoulli trial)에 대해 로그가능도는 이렇게 된다.

    $$
    \ell(p) = k \log p + (n-k)\log(1-p)
    $$

    미분하여 0으로 두면 이렇게 된다.

    $$
    \frac{d\ell}{dp} = \frac{k}{p} - \frac{n-k}{1-p} = 0 \implies k(1-p) = (n-k)p \implies k = np
    $$

    $$
    \hat{p} = \frac{k}{n} = \frac{\sum x_i}{n} = \bar{x}
    $$

    $0 < k < n$ 이면 $\ell''(p) = -k/p^2 - (n-k)/(1-p)^2 < 0$ 이므로 이 정류점이 유일한 최대점이다. 위의 미분은 $k/p$ 와 $(n-k)/(1-p)$ 가 모두 의미를 가질 때의 계산이므로 경계는 따로 본다. $k = 0$ 이면 $\ell(p) = n\log(1-p)$ 가 $[0,1)$ 에서 감소하므로 최대점은 $\hat p = 0$, $k = n$ 이면 $\ell(p) = n\log p$ 가 증가하므로 $\hat p = 1$ 이다(관례 $0\log 0 = 0$). 두 경우 모두 $\hat p = k/n = \bar x$ 이므로, $0 \leq k \leq n$ 인 모든 $k$ 와 $n$ 에 대해 MLE 는 $\bar x$ 다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
베르누이 관측값 하나에 대한 피셔 정보량을 계산하고 $\hat{p}$의 점근분산을 유도하라.

</div>

??? success "풀이"
    Bernoulli$(p)$ 관측값 하나에 대해 로그가능도는 $\ell(p) = x\log p + (1-x)\log(1-p)$이다. 2계도함수는 이렇게 된다.

    $$
    \frac{d^2\ell}{dp^2} = -\frac{x}{p^2} - \frac{1-x}{(1-p)^2}
    $$

    ($E[X] = p$를 사용하여) 기댓값에 음수를 취하면 이렇게 된다.

    $$
    I(p) = -E\!\left[\frac{d^2\ell}{dp^2}\right] = \frac{p}{p^2} + \frac{1-p}{(1-p)^2} = \frac{1}{p} + \frac{1}{1-p} = \frac{1}{p(1-p)}
    $$

    $n$개의 관측값에 기반한 $\hat{p}$의 점근분산은 이렇게 된다.

    $$
    \operatorname{Var}(\hat{p}) \approx \frac{1}{nI(p)} = \frac{p(1-p)}{n}
    $$

    표본비율의 분산에 대한 익숙한 공식이다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
10번 던져 앞면이 0번 나오면 MLE는 $\hat{p} = 0$을 준다. 이것이 왜 문제인지 설명하고 대안적인 접근을 하나 서술하라.

</div>

??? success "풀이"
    MLE $\hat{p} = 0$은 이 동전에서 앞면이 결코 나올 수 없다는 뜻인데, 관측값 10개만으로 내리기에는 극단적인 결론이다. 문제는 특히 소표본에서 MLE가 비합리적인 경계값 추정값을 낼 수 있다는 것이다.

    한 가지 대안은 **라플라스 평활**(또는 균등 사전분포(prior distribution)를 쓴 베이즈 접근)이다. 자료에 "가상의 성공" 하나와 "가상의 실패" 하나를 더하여 $\hat{p}_{\text{Laplace}} = (0+1)/(10+2) = 1/12 \approx 0.083$을 얻는다. 자료에 근거하면서도 0이라는 추정값을 피한다. 더 형식적으로 이는 Beta$(1,1)$(균등) 사전분포 아래의 사후평균에 해당하며 $\hat{p}_{\text{베이즈}} = (k+1)/(n+2)$를 준다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
연습문제 1의 자료($n=20$, 앞면 13번)로 $H_0: p=0.5$를 **왈드 검정**, **점수 검정**, **가능도비(likelihood ratio) 검정** 세 가지로 각각 수행하고 결과를 비교하라. 세 검정은 어떤 관계인가?

</div>

??? success "풀이"
    $\hat p = 0.65$이다.

    **왈드 검정.** MLE에서 평가한 정보량을 쓴다.

    $$
    z_W = \frac{\hat p - p_0}{\sqrt{\hat p(1-\hat p)/n}} = \frac{0.15}{0.1067} = 1.406, \qquad p\ \text{값} = 0.160
    $$

    **점수 검정.** 귀무가설(null hypothesis) 아래의 정보량을 쓴다.

    $$
    z_S = \frac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}} = \frac{0.15}{0.1118} = 1.342, \qquad p\ \text{값} = 0.180
    $$

    **가능도비 검정.**

    $$
    \Lambda = 2\left\{\ell(\hat p)-\ell(p_0)\right\} = 2\left\{13\ln0.65+7\ln0.35-20\ln0.5\right\} = 1.828
    $$

    $H_0$ 아래에서 $\Lambda$ 가 근사적으로 $\chi^2_1$ 을 따르므로 $p$ 값은 $0.176$이다.

    **비교.** 셋 다 5%에서 기각하지 못하고 $p$ 값이 0.16~0.18로 비슷하다. 참고로 정확 이항검정은 0.263으로 꽤 다르다.

    **세 검정의 관계.** 모두 $n\to\infty$에서 **점근적으로 동등**하며 $H_0$ 아래에서 $\chi^2_1$을 따른다. 차이는 로그가능도 곡선을 어디서 재느냐에 있다.

    | 검정 | 재는 방식 | 기하적 그림 |
    |---|---|---|
    | 왈드 | $\hat\theta$와 $\theta_0$의 **거리**, $\hat\theta$에서의 곡률로 표준화 | 봉우리에서의 수평 거리 |
    | 점수 | $\theta_0$에서의 **기울기** | 귀무값에서 곡선이 얼마나 가파른가 |
    | 가능도비 | $\ell(\hat\theta)-\ell(\theta_0)$, **높이 차이** | 봉우리와 귀무값의 수직 거리 |

    **실무적 권고는 가능도비 검정이다.** 이유는 두 가지다. 첫째, **모수화에 불변**이다. $p$로 검정하든 로그오즈로 검정하든 같은 값이 나온다. 왈드는 그렇지 않아서 $p$로 하느냐 $\ln\{p/(1-p)\}$로 하느냐에 따라 결과가 달라진다. 둘째, 로그가능도가 이차식에서 멀어질수록 왈드가 부정확해지는데(경계 근처에서 특히 심하다) 가능도비는 훨씬 잘 버틴다.

    점수 검정은 $\hat\theta$를 구하지 않아도 계산할 수 있다는 장점이 있어, 모형을 적합하기 전에 변수 추가의 효과를 미리 보는 데 쓰인다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
$n=10$, 앞면 0번인 경우로 돌아가자. 왈드 구간은 쓸 수 없다. **프로파일 가능도 구간**을 구하고 윌슨 구간·클로퍼–피어슨 구간과 견주어라.

</div>

??? success "풀이"
    **프로파일 가능도 구간.** 가능도비 검정을 뒤집어

    $$
    \left\{p:\ 2\left\{\ell(\hat p)-\ell(p)\right\} \le \chi^2_{0.95,\,1} = 3.841\right\}
    $$

    을 구간으로 삼는다. $k=0$이면 $\ell(p) = 10\ln(1-p)$이고 $\hat p = 0$에서 $\ell(\hat p) = 0$이므로

    $$
    -20\ln(1-p) \le 3.841 \implies p \le 1-e^{-0.1921} = 0.1748
    $$

    이다. 구간은 $(0,\ 0.175)$다.

    **비교.**

    | 방법 | 95% 구간 |
    |---|---|
    | 왈드 | $[0,\ 0]$ — 쓸 수 없음 |
    | 프로파일 가능도 | $(0,\ 0.175)$ |
    | 윌슨 | $(0,\ 0.278)$ |
    | 클로퍼–피어슨 | $(0,\ 0.308)$ |
    | 3의 법칙 | $(0,\ 0.30)$ |

    **읽는 법.** 프로파일 가능도 구간이 가장 좁고 클로퍼–피어슨이 가장 넓다. 클로퍼–피어슨은 포함확률이 명목값 **이상**임을 보장하느라 보수적이고, 프로파일 구간은 카이제곱 근사에 기대므로 이 극단적인 상황에서는 다소 낙관적이다.

    **핵심은 왈드만 빼고 나머지는 다 쓸 만하다**는 점이다. 왈드가 무너지는 이유는 로그가능도를 $\hat p$ 근처에서 **이차함수로 근사**하는데, $\hat p = 0$이 모수공간의 경계라 그 근사가 성립하지 않기 때문이다. 실제로 $k=0$일 때 로그가능도 $10\ln(1-p)$는 $p=0$에서 기울기가 $-10$으로 0이 아니다. 봉우리가 아니라 절벽 끝인 셈이다.

    **일반 원리.** 추정값이 모수공간의 경계에 있거나 로그가능도가 심하게 비대칭이면 왈드 방법을 쓰면 안 된다. 프로파일 가능도나 정확 방법으로 옮겨야 한다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
로그오즈 $\theta = \ln\{p/(1-p)\}$의 MLE를 구하고 델타 방법으로 그 표준오차를 구하라. $\theta$ 척도의 왈드 구간을 $p$ 척도로 되돌린 것과 $p$ 척도에서 바로 만든 왈드 구간을 견주어라($n=20$, $k=13$).

</div>

??? success "풀이"
    **MLE.** 불변성에 따라

    $$
    \hat\theta = \ln\frac{\hat p}{1-\hat p} = \ln\frac{0.65}{0.35} = 0.6190
    $$

    **표준오차.** $g(p) = \ln\{p/(1-p)\}$의 도함수가 $g'(p) = 1/\{p(1-p)\}$이므로

    $$
    \operatorname{SE}(\hat\theta) \approx \frac{1}{\hat p(1-\hat p)}\sqrt{\frac{\hat p(1-\hat p)}{n}} = \frac{1}{\sqrt{n\hat p(1-\hat p)}} = \frac{1}{\sqrt{20(0.2275)}} = 0.4688
    $$

    **두 구간.**

    *($p$ 척도에서 바로)*

    $$
    0.65 \pm 1.96(0.1067) = (0.441,\ 0.859)
    $$

    *($\theta$ 척도에서 만들어 되돌림)*

    $$
    0.6190 \pm 1.96(0.4688) = (-0.300,\ 1.538)
    $$

    이고 로지스틱 변환 $p = e^\theta/(1+e^\theta)$로 되돌리면

    $$
    (0.426,\ 0.823)
    $$

    **다르다.** 두 번째 구간은 비대칭이며($\hat p$에서 아래로 0.224, 위로 0.173) 언제나 $(0,1)$ 안에 머문다. 첫 번째는 대칭이고 $\hat p$가 극단적이면 $[0,1]$을 벗어난다.

    **어느 쪽이 나은가.** 일반적으로 **로그오즈 척도에서 만드는 쪽**이 낫다. 로그가능도가 $\theta$ 척도에서 이차함수에 훨씬 가깝기 때문이고, 이것이 왈드 근사의 전제다. 모수공간이 $\mathbb{R}$ 전체로 펴져 경계 문제도 사라진다.

    **일반 교훈.** **왈드 구간은 모수화에 의존한다.** 분산, 비율, 위험비(hazard ratio)처럼 경계가 있거나 추정량의 분포가 비대칭인 모수는 로그나 로짓 척도에서 구간을 만들고 되돌리는 것이 표준적인 관행이다. 반면 가능도비 구간은 단조변환에 불변이라 이런 고민이 없다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
세 병원에서 각각 $n_i$번의 수술 중 $k_i$번 성공했다. (가) 세 병원의 성공률이 모두 다르다고 보는 모형과 (나) 모두 같다고 보는 모형의 MLE를 각각 구하고, 가능도비 검정으로 두 모형을 비교하는 통계량과 자유도를 적어라.

</div>

??? success "풀이"
    **(가) 포화모형.** 각 병원이 독립이므로 로그가능도가 분리되고

    $$
    \hat p_i = \frac{k_i}{n_i}, \qquad i=1,2,3
    $$

    이다. 모수가 3개다.

    **(나) 축소모형.** 공통 $p$에 대해

    $$
    \ell(p) = \left(\sum_i k_i\right)\ln p + \left(\sum_i (n_i-k_i)\right)\ln(1-p)
    $$

    이므로

    $$
    \hat p = \frac{\sum_i k_i}{\sum_i n_i}
    $$

    로 전체를 합친 비율이다. 모수가 1개다.

    **가능도비 통계량.**

    $$
    \Lambda = 2\left\{\sum_{i=1}^3\left(k_i\ln\hat p_i + (n_i-k_i)\ln(1-\hat p_i)\right) - \left(\sum_i k_i\ln\hat p + \sum_i(n_i-k_i)\ln(1-\hat p)\right)\right\}
    $$

    자유도는 모수 개수의 차이인 $3-1 = 2$이므로, 세 성공률이 같다는 $H_0$ 아래에서 $n_i \to \infty$ 일 때 $\Lambda$ 는 근사적으로 $\chi^2_2$ 를 따른다(윌크스 정리; 공통 $p$ 가 $0$ 과 $1$ 사이의 내부점이어야 한다).

    **알아 둘 점.**

    - 이 $\Lambda$를 **이탈도(deviance)** 라 부르며, 일반화선형모형(generalized linear model)에서 내포된 모형을 비교하는 표준 도구다. 로지스틱 회귀에서 "병원"을 요인으로 넣은 모형과 절편(intercept)만 있는 모형을 비교하는 것과 같다.
    - 같은 자료에 카이제곱 동질성 검정(test of homogeneity)을 적용해도 되고, 두 통계량은 점근적으로 동등하다. 가능도비 쪽을 $G^2$, 피어슨 쪽을 $X^2$이라 부른다.
    - 기대도수가 작으면 두 근사 모두 나빠진다. 그때는 정확검정이나 순열검정(permutation test)을 쓴다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
설명변수(explanatory variable) $x$가 있는 로지스틱 회귀에서 자료가 **완전히 분리**되면($x < c$인 모든 관측이 0, $x > c$인 모든 관측이 1) MLE가 존재하지 않는다. 왜 그런지 설명하고 대처법을 적어라.

</div>

??? success "풀이"
    **왜 존재하지 않는가.** 로지스틱 회귀에서 $P(Y=1\mid x) = \sigma(\beta_0+\beta_1x)$이다($\sigma(z) = 1/(1+e^{-z})$ 는 로지스틱 함수다). 완전분리가 있으면 기울기 $\beta_1$을 키울수록 모든 관측의 예측확률이 관측된 값(0 또는 1)에 가까워지므로 가능도가 계속 커진다.

    $$
    \beta_1 \to \infty \implies \ell(\boldsymbol\beta) \to 0 \quad (\text{상한})
    $$

    그러나 이 상한은 **달성되지 않는다.** 로그가능도가 위로 유계이지만 최댓값이 무한대에서만 접근되므로 MLE가 존재하지 않는다. 수치 최적화는 수렴하지 않고 계수와 표준오차가 발산한다.

    **증상.** 소프트웨어가 "완전분리" 경고를 내거나, 계수 추정값이 $\pm20$ 이상으로 터무니없이 크고 표준오차가 더 크게 나온다($\hat\beta = 15$, $\operatorname{SE} = 3000$ 식). 왈드 검정의 $z = \hat\beta/\operatorname{SE}$가 0으로 가서 **무한히 강한 효과인데 유의하지 않다고 나오는** 역설적 결과가 생긴다.

    **대처.**

    - **퍼스 보정(Firth 방법).** 가능도에 제프리스 사전분포에 해당하는 벌점 $|I(\boldsymbol\beta)|^{1/2}$을 곱한다. 유한한 추정값이 언제나 존재하고, 덤으로 소표본 편향도 줄여 준다. **현재 표준 권고**이며 R의 `logistf`, Python의 여러 구현이 있다.
    - **약한 정보 사전분포.** 계수에 $t_1(0, 2.5)$ 같은 사전분포를 두는 베이즈 접근이다. 실질적으로 퍼스 방법과 비슷한 역할을 한다.
    - **벌점회귀.** 능형(L2)이나 라쏘(L1)를 쓰면 계수가 유한하게 눌린다.
    - **왈드 대신 프로파일 가능도 구간.** 계수가 발산해도 프로파일 구간은 한쪽이 무한인 형태로 의미 있는 답을 준다.

    **하지 말아야 할 것.** 문제를 일으키는 변수를 그냥 빼는 것은 최악이다. 완전분리는 **그 변수가 결과를 완벽히 예측한다**는 뜻이고, 이는 통계적 문제이기 이전에 정보다. 그 변수가 결과의 일부이거나 결과 이후에 측정된 것은 아닌지(정보 누출) 먼저 확인해야 한다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
$\text{Beta}(a,b)$ 사전분포 아래에서 $p$의 **[MAP](../../glossary.md#map) 추정값**과 **사후평균**을 구하고, MLE와의 관계를 밝혀라. 세 추정값이 일치하는 조건은 무엇인가?

</div>

??? success "풀이"
    사후분포(posterior distribution)는 $\text{Beta}(a+k,\ b+n-k)$이다.

    **사후평균.**

    $$
    \hat p_{\text{mean}} = \frac{a+k}{a+b+n}
    $$

    **MAP.** $\text{Beta}(\alpha,\beta)$의 최빈값(mode)이 $\alpha,\beta>1$일 때 $(\alpha-1)/(\alpha+\beta-2)$이므로

    $$
    \hat p_{\text{MAP}} = \frac{a+k-1}{a+b+n-2}
    $$

    **MLE.** $\hat p = k/n$.

    **관계.**

    - $a=b=1$(균등 사전분포)이면 $\hat p_{\text{MAP}} = k/n = \hat p_{\text{MLE}}$다. **균등 사전분포의 MAP는 MLE와 같다.** 사후분포가 가능도에 비례하므로 당연하다. 반면 사후평균은 $(k+1)/(n+2)$로 다르다(라플라스 평활).
    - $a=b=1/2$(제프리스 사전분포)이면 $1 \le k \le n-1$ 일 때 $\hat p_{\text{MAP}} = (k-0.5)/(n-1)$, 사후평균은 $(k+0.5)/(n+1)$이다.
    - $n\to\infty$이면 셋 모두 $k/n$으로 수렴한다. 사전분포의 영향이 $O(1/n)$로 사라진다.

    **세 값이 모두 일치하는 조건.** $\text{Beta}(\alpha,\beta)$ 에서 최빈값과 평균을 같다고 놓으면 $(\alpha-1)/(\alpha+\beta-2) = \alpha/(\alpha+\beta)$, 곧 $\alpha(\alpha+\beta-2) = (\alpha-1)(\alpha+\beta)$ 이고 이것을 정리하면 $\alpha = \beta$ 다. 그러므로 MAP와 사후평균이 같으려면 $a+k = b+n-k$가 필요하다. 그러면 두 값이 모두 $1/2$ 이므로, MLE까지 맞추려면 $k/n = 1/2$, 곧 $k = n/2$ 여야 하고, 이것을 앞의 조건에 넣으면 $a = b$ 다. 즉 **대칭 사전분포($a = b$)에서 정확히 절반이 성공했을 때**만 셋이 모두 $1/2$로 일치한다. 균등 사전분포($a=b=1$)는 MAP와 MLE를 $k$ 와 상관없이 같게 만들지만, 사후평균까지 같아지는 것은 역시 $k = n/2$ 일 때뿐이다.

    **해석.** MAP는 "사후분포의 봉우리", 사후평균은 "사후분포의 무게중심"이다. 사후분포가 비대칭이면 둘이 갈라지며, 왜도(skewness)가 심한 경계 근처에서 차이가 크다. $k=0$, $n=10$, 균등 사전분포라면 MAP는 0이지만 사후평균은 $1/12$다. **MAP는 MLE의 문제(경계값)를 물려받지만 사후평균은 그렇지 않다.**

    어느 쪽을 쓸지는 손실함수가 정한다. 제곱오차 손실이면 사후평균, 0-1 손실이면 MAP, 절대오차 손실이면 사후중앙값이 최적이다.

---

## 정리하며

**$k/n$ 이 정말 가장 그럴듯한 값인가?** 그렇다. 가능도를 최대로 만드는 값을 구하면 정확히 $k/n$ 이 나온다. 이번에는 짐작이 맞았지만 늘 그런 것은 아니다. 끝점을 모르는 균등분포에서는 가능도가 표본의 최댓값을 고르는데, 누구나 떠올리는 답은 아니다. 그래서 짐작 대신 가능도라는 하나의 원칙으로 답을 구한다. 이 쪽에서 가장 작게 만든 비용함수는 로지스틱 회귀와 신경망이 쓰는 이진 교차엔트로피와 같은 식이다.

베르누이의 최대가능도추정량은 **표본비율**이다.

$$
\hat p = \frac{1}{n}\sum_{i=1}^n x_i
$$

- **유도가 가장 단순한 경우다.** 로그가능도가 $\left(\sum x_i\right)\log p+\left(n-\sum x_i\right)\log(1-p)$ 이고, 미분해 $0$ 으로 두면 곧바로 나온다.
- **직관과 일치한다.** $10$ 번 던져 앞면이 $7$ 번 나왔으면 $\hat p=0.7$ 이다. 최대가능도가 상식적인 답을 준다는 것이 이 예의 요점이다.
- **불편이며 효율적이다.** $\mathbb{E}[\hat p]=p$ 이고 분산 $p(1-p)/n$ 이 크라메르–라오 하한과 정확히 같다. **더 나은 불편추정량(unbiased estimator)은 존재하지 않는다.**
- **$\sum x_i$ 가 충분통계량이다.** 어느 시행에서 성공했는지는 $p$ 에 관해 아무 정보도 주지 않으며, 성공 횟수만 알면 된다.
- **경계에서 주의가 필요하다.** 모두 성공이면 $\hat p=1$ 이고 표준오차 추정이 $0$ 이 된다. 소표본 비율 추정에서 이 문제가 실제로 생기며, 8장의 윌슨 구간 같은 대안이 그래서 나온다.

다음 절 **[정규분포의 최대가능도](mle_normal.md)**로 넘어간다. 모수가 둘이라 연립방정식을 풀어야 하고, 분산추정량에서 익숙한 $n$ 대 $n-1$ 문제가 다시 나타난다.
