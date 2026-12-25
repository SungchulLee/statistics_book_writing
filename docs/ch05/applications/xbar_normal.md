# X̄의 표집분포 (정규분포)

## 개요

실험이 비싸서 표본을 두 개밖에 얻지 못했다고 하자. 앞의 두 쪽에서는 표본평균(sample mean)이 언제쯤 정규분포에 가까워지는지를 물었다. 균등 모집단에서는 다섯 개면 충분했고, 지수 모집단에서는 서른 개로도 모자랐다.

**자료를 뽑은 모집단이 처음부터 정규분포라면 몇 개가 필요한가? 두 개로도 되는가?**

이 사실이 고전적 추론 전체를 떠받친다. $t$ 검정도, $t$ 신뢰구간도, 분산분석(analysis of variance)도 모두 모집단이 정규라는 가정 위에서 정확한 분포를 갖는다. 뒤집어 말하면 그 가정이 깨지는 순간 모든 것이 근사로 내려앉는다는 뜻이기도 하다.

---

## 1. 모집단 모형

모집단이 표준정규분포를 따른다고 하자. 즉 $\mu = 0$, $\sigma^2 = 1$인 경우다.

$$
X \sim N(\mu, \sigma^2) = N(0, 1)
$$

---

## 2. 근사가 아니라 정확하다

들머리의 물음에 식으로 답한다. 확률표본 $X_1, X_2, \ldots, X_n \overset{\text{iid}}{\sim} N(\mu, \sigma^2)$에 대해 표본평균은 다음 분포를 갖는다.

$$
\bar{X} \sim N\!\left(\mu, \frac{\sigma^2}{n}\right)
$$

앞의 두 쪽에서는 같은 모양의 식에 "$n$이 크면 근사적으로"라는 단서가 붙어 있었다. 여기에는 없다. 독립인 정규확률변수의 선형결합은 그 자체가 다시 정규분포이고 $\bar{X} = \frac{1}{n}\sum_{i=1}^n X_i$가 바로 그런 선형결합이므로, 표본크기가 얼마든 $\bar{X}$는 정확히 정규분포를 따른다. 점근적 논증이 전혀 필요 없다.

표준화하면 익숙한 꼴이 된다.

$$
Z = \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \sim N(0, 1)
$$

---

## 3. 정규에서는 모양이 그대로이고 폭만 준다

앞의 두 쪽과 똑같은 그림을 이번에는 정규 모집단에서 그린다. 맨 위는 모집단, 가운데는 거기서 뽑은 **표본 하나**, 맨 아래는 그런 표본을 1만 번 뽑아 얻은 표본평균들의 분포다. 세 패널의 가로축 눈금을 같게 묶어 두었으므로 산포를 눈으로 직접 견줄 수 있다. 이번에는 맨 위와 맨 아래의 모양이 같고 폭만 다를 것이다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 정규 모집단에서 표본평균의 표집분포(sampling distribution). $N(0, 1)$에서 뽑아 만든 모집단 1만 개에서 $n = 5$씩 비복원으로 뽑아 표본평균을 계산하는 일을 1만 번 반복한다.

**(1)** $\bar X$의 평균, 표준편차, 그리고 **분포의 모양**이 각각 무엇이 되어야 하는지 이론으로 적고, 앞의 두 쪽(균등·지수)과 무엇이 다른지 말하시오.

**(2)** 모의실험으로 (1)을 확인하시오. 모양이 정규인지를 왜도(skewness)·초과첨도와 적합도 검정(goodness-of-fit test)으로 재어 보시오.

</div>

??? success "풀이"

    **(1) 이론값.** $N(0,1)$은 $\mu = 0$, $\sigma = 1$이므로 중심과 폭은 앞의 두 쪽과 똑같은 공식에서 나온다.

    $$
    E[\bar X] = \mu = 0, \qquad
    \operatorname{sd}(\bar X) = \frac{\sigma}{\sqrt{n}} = \frac{1}{\sqrt{5}} = 0.44721
    $$

    달라지는 것은 **모양**이다. 아래 5절의 정리 1에 따라 $\bar X \sim N(0, 1/5)$이 모든 $n$에서 정확히 성립하므로

    $$
    \text{왜도}(\bar X) = 0, \qquad \text{초과첨도}(\bar X) = 0
    $$

    이고, 이것이 $n = 5$에서도 **근사가 아니라 등호**다.

    앞의 두 쪽과 견주면 차이가 분명해진다. 모집단의 왜도를 $\gamma_1$, 첨도(kurtosis)를 $\beta_2$라 하면 독립인 합에서 $\bar X$의 왜도는 $\gamma_1/\sqrt{n}$, 초과첨도는 $(\beta_2 - 3)/n$이다. $n = 5$에 넣으면

    | 모집단 | $\gamma_1$ | $\beta_2$ | $\bar X$의 왜도 | $\bar X$의 초과첨도 |
    |---|---|---|---|---|
    | 균등 | $0$ | $1.8$ | $0$ | $-0.240$ |
    | 지수 | $2$ | $9$ | $0.894$ | $+1.200$ |
    | 정규 | $0$ | $3$ | $0$ | $0$ |

    가 된다. 균등은 대칭이라 왜도는 맞히지만 꼬리가 정규보다 짧고(음의 초과첨도), 지수는 왜도부터 틀린다. **셋 가운데 정규만 두 칸이 모두 $0$이고, 그래서 $n$을 키울 필요가 없다.**

    비복원으로 뽑으므로 엄밀하게 겨냥하는 것은 $N(0,1)$ 자체가 아니라 **실현된 유한모집단 1만 개**이고, 유한모집단 수정 $\sqrt{(10000-5)/9999} = 0.99980$이 붙는다. 소수 넷째 자리에서 겨우 보이는 크기다.

    **(2) 모의실험.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    np.random.seed(1)

    sample_size = 5
    n_samples = 10_000
    n_population = 10_000

    # N(0,1)에서 큰 모집단을 만든다.
    population = np.random.normal(loc=0, scale=1, size=n_population)

    # 표본을 딱 하나 뽑는다. 현실에서 우리가 실제로 갖게 되는 것이 이것뿐이다.
    # 아래 가운데 패널에 점 몇 개로 그려진다.
    single_sample = np.random.choice(population, size=sample_size, replace=False)

    # 표본을 반복해 뽑으며 표본평균을 기록한다. 이 값들의 분포가 표집분포다.
    sample_means = [
        np.mean(np.random.choice(population, size=sample_size, replace=False))
        for _ in range(n_samples)
    ]
    sample_means = np.asarray(sample_means)

    # 이론값과 모의값을 나란히 둔다. 비복원으로 뽑으므로 직접 겨냥하는 것은
    # N(0,1) 자체가 아니라 실현된 유한모집단 1만 개이고, 유한모집단 수정이 붙는다.
    mu_pop, sd_pop = population.mean(), population.std()
    fpc = np.sqrt((n_population - sample_size) / (n_population - 1))
    se_realized = sd_pop / np.sqrt(sample_size) * fpc
    print(f"N(0,1) 이론        평균 = 0.0000,  sigma/sqrt(n) = {1 / np.sqrt(sample_size):.4f}")
    print(f"실현 모집단 1만 개  평균 = {mu_pop:+.4f},  s/sqrt(n)*fpc = {se_realized:.4f}")
    print(f"모의 1만 회        평균 = {sample_means.mean():+.4f},  표준편차      = {sample_means.std(ddof=1):.4f}")
    print(f"몬테카를로 오차     평균 {se_realized / np.sqrt(n_samples):.4f},  표준편차 {se_realized / np.sqrt(2 * n_samples):.4f}")

    # 모양을 잰다. 정규라면 왜도와 초과첨도가 둘 다 0 이어야 한다.
    print(f"모의 왜도 = {stats.skew(sample_means):+.4f},  초과첨도 = {stats.kurtosis(sample_means):+.4f}")
    ks = stats.kstest(sample_means, "norm", args=(mu_pop, se_realized))
    print(f"KS 적합도검정  D = {ks.statistic:.4f},  p = {ks.pvalue:.4f}")

    # 모집단과 표집분포를 나란히 그린다.
    # 세 패널을 sharex=True 로 묶는 것이 이 그림의 핵심 장치다.
    # 가로축 눈금이 같아야 세 분포의 **산포**를 직접 견줄 수 있다.
    #   위   모집단      : 가장 넓다
    #   가운데 표본 하나  : 모집단에서 뽑은 점 몇 개
    #   아래  표집분포    : 눈에 띄게 좁다. 이 좁아짐이 sigma/sqrt(n) 이다.
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    ax0.hist(population, bins=100, edgecolor="white")
    ax0.set_title("Population Distribution N(0, 1)")

    ax1.scatter(single_sample, np.zeros_like(single_sample), s=100)
    ax1.set_title(f"Sample Distribution (n = {sample_size})")

    ax2.hist(sample_means, bins=100, edgecolor="white")
    ax2.set_title("Sampling Distribution of X-bar")

    plt.tight_layout()
    plt.show()
    ```

    출력:

    ```
    N(0,1) 이론        평균 = 0.0000,  sigma/sqrt(n) = 0.4472
    실현 모집단 1만 개  평균 = +0.0098,  s/sqrt(n)*fpc = 0.4466
    모의 1만 회        평균 = +0.0109,  표준편차      = 0.4561
    몬테카를로 오차     평균 0.0045,  표준편차 0.0032
    모의 왜도 = -0.0069,  초과첨도 = +0.0360
    KS 적합도검정  D = 0.0106,  p = 0.2106
    ```

    ![정규모집단, 표본 하나, 표본평균의 표집분포](./img/xbar_normal_42.png)

    **중심.** 실현된 모집단 1만 개의 평균이 $+0.0098$이다. 1만 개를 뽑을 때 평균의 표준오차가 $1/\sqrt{10000} = 0.01$이니 표준오차 하나만큼 비껴난 것이고, 비복원 $\bar X$가 겨냥하는 것은 $0$이 아니라 이 $+0.0098$이다. 모의 평균 $+0.0109$는 거기서 몬테카를로(Monte Carlo) 오차 $0.0045$의 $0.24$배만큼 떨어져 있어 잘 맞는다.

    **폭.** 모의 표준편차 $0.4561$은 겨냥값 $0.4466$보다 $2.1\%$ 크다. 표준편차 자체의 몬테카를로 오차가 $\mathrm{SE}/\sqrt{2B} = 0.0032$이므로 $3.0$배 어긋난 셈이고, 1만 번치고는 운이 나쁜 쪽이다. 위 코드에서 `n_samples` 만 늘려 다시 돌리면 5만 번에서 $0.4507$, 20만 번에서 $0.4480$이 되어 겨냥값으로 다가가고, 같은 모집단에서 다른 난수로 200만 번을 뽑으면 $0.4464$(몬테카를로 오차 $0.0002$)으로 겨냥값 $0.4466$에 닿는다. **체계적 차이가 아니라 몬테카를로 요동이다.**

    세 수를 낸 코드다. 앞의 둘은 위 블록을 `n_samples` 만 바꿔 그대로 다시 돌린 것이고, 마지막은 같은 `population` 에서 따로 만든 생성기로 비복원 표본 200만 개를 뽑은 것이다.

    ```python
    for n_big in (50_000, 200_000):
        np.random.seed(1)                                   # 위 블록과 같은 시드, 같은 순서
        population = np.random.normal(loc=0, scale=1, size=n_population)
        np.random.choice(population, size=sample_size, replace=False)   # single_sample 몫
        means_big = np.asarray([
            np.mean(np.random.choice(population, size=sample_size, replace=False))
            for _ in range(n_big)
        ])
        print(f"{n_big:>9,} 번   표준편차 {means_big.std(ddof=1):.4f}")

    g = np.random.default_rng(2024)
    idx = g.integers(0, n_population, size=(2_000_000, sample_size))
    ok = (np.diff(np.sort(idx, axis=1), axis=1) > 0).all(axis=1)   # 겹친 행을 버리면 비복원 표본
    means_big = population[idx[ok]].mean(axis=1)
    print(f"{ok.sum():>9,} 번   표준편차 {means_big.std(ddof=1):.4f}"
          f"   (몬테카를로 오차 {means_big.std(ddof=1) / np.sqrt(2 * ok.sum()):.4f})")
    ```

    출력:

    ```
       50,000 번   표준편차 0.4507
      200,000 번   표준편차 0.4480
    1,997,968 번   표준편차 0.4464   (몬테카를로 오차 0.0002)
    ```

    **모양.** 여기가 이 쪽의 요점이다. 왜도 $-0.0069$는 표준오차 $\sqrt{6/B} = 0.0245$의 $0.3$배, 초과첨도 $+0.0360$은 표준오차 $\sqrt{24/B} = 0.0490$의 $0.7$배다. 둘 다 $0$과 구별되지 않는다. [KS](../../glossary.md#ks) 검정도 $p = 0.21$로 기각하지 못한다. 같은 $n = 5$에서 균등 모집단이라면 초과첨도가 $-0.240$으로 표준오차의 $5$배, 지수 모집단이라면 왜도가 $0.894$로 표준오차의 $37$배가 되어 검정이 가차없이 기각할 값이다.

    물론 적합도 검정은 정규성(normality)을 **증명**하지 못한다. 기각하지 못했다는 것뿐이다. 정확성을 주는 것은 5절 정리 1의 적률생성함수 계산이고, 모의실험은 그것과 어긋나지 않는다는 것만 보일 수 있다. 그리고 이 쪽에서는 그것으로 충분하다. **어긋날 자리가 애초에 없기 때문이다.**

---

## 4. 달라진 것은 폭뿐이다

맨 위의 모집단 분포는 종 모양이다. 정규분포이니 당연하다. 맨 아래의 표집분포도 종 모양이고 같은 평균 $\mu = 0$을 중심으로 한다. 달라진 것은 폭뿐이다. 표집분포는 모집단보다 $\sqrt{n}$배 **좁아**, $n = 5$에서 모집단의 $\sigma = 1$에 비해 표준오차가 $\sigma/\sqrt{5} \approx 0.447$이다.

균등이나 지수의 경우와 결정적으로 다른 점이 여기 있다. 그 두 쪽에서는 아래 패널이 종 모양에 **가까워진** 것이었고 $n$이 작을 때는 정규와의 차이가 눈에 띄었다. 여기서는 그 차이가 없다. 표집분포의 정규성이 근사가 아니라 **정확**하다.

그러니 $n$을 바꿀 때 달라지는 것도 폭 하나뿐이다. 모양은 언제나 정규이고 표준편차만 $\sqrt n$에 반비례해 줄어든다.

| 분포 | 표준편차 |
|---|---|
| 모집단 $X$ | $\sigma = 1$ |
| $n = 5$일 때 $\bar{X}$ | $\sigma / \sqrt{5} \approx 0.447$ |
| $n = 25$일 때 $\bar{X}$ | $\sigma / \sqrt{25} = 0.200$ |
| $n = 100$일 때 $\bar{X}$ | $\sigma / \sqrt{100} = 0.100$ |

---

## 5. 정확한 정규성의 증명

말로 한 논증을 적률생성함수로 확인해 두자. 곱하고 치환하는 세 줄이면 끝난다.

<div class="thmbox" markdown>

### 정리 1. 정규모집단의 표본평균은 정확히 정규다 { .thm }

$X_1, \ldots, X_n \overset{\text{iid}}{\sim} N(\mu, \sigma^2)$이면 $\bar{X} \sim N(\mu, \sigma^2/n)$이다.

</div>

??? proof "증명"

    $X_i$의 적률생성함수([MGF](../../glossary.md#mgf))는 이렇게 된다.

    $$
    M_{X_i}(t) = \exp\!\left(\mu t + \frac{\sigma^2 t^2}{2}\right)
    $$

    $X_i$들이 독립이므로 합 $S_n = \sum_{i=1}^n X_i$의 MGF는 각 MGF의 곱이다.

    $$
    M_{S_n}(t) = \prod_{i=1}^n M_{X_i}(t) = \exp\!\left(n\mu t + \frac{n\sigma^2 t^2}{2}\right)
    $$

    $\bar{X} = S_n / n$의 MGF는 이렇게 된다.

    $$
    M_{\bar{X}}(t) = M_{S_n}(t/n) = \exp\!\left(\mu t + \frac{\sigma^2 t^2}{2n}\right)
    $$

    이는 $N(\mu, \sigma^2/n)$의 MGF이다. MGF가 분포를 유일하게 결정하므로 $\bar{X} \sim N(\mu, \sigma^2/n)$이다. $\square$

---

<div class="aibox" markdown>

**AI로 보는 통계학 1.** 정확히 $\sqrt n$ 이어야 하는 까닭 — 층을 쌓을 때 $\sqrt n$ 으로 나누는 까닭

정리 1 이 서는 까닭은 **정규분포끼리 더하면 다시 정규분포**이고 그때 분산이 계수의
제곱으로 더해지기 때문이다. $X_i$ 를 $a_i$ 배 해서 더하면

$$
a_1X_1+\cdots+a_nX_n\sim\mathrm N\!\left(\sum a_i\mu_i,\ \sum a_i^2\sigma_i^2\right)
$$

가 된다. $a_i=\frac1n$ 을 넣은 것이 정리 1 의 $\bar X \sim N(\mu,\ \sigma^2/n)$ 이고,
제곱이 들어가므로 표준편차가 $n$ 이 아니라 $\sqrt n$ 으로 줄어든다. **계수가 제곱되어
분산에 들어간다**는 이 한 가지가 이 쪽의 전부다.

신경망의 한 층이 하는 일이 글자 그대로 이것이다. 앞 층에서 온 값 $n$ 개에 가중치를 곱해
더하는 것, 곧 선형결합이다. 가중치는 처음에 난수로 정하는데 — 이것을 **초기화**라 한다 —
그 난수의 표준편차를 얼마로 잡을지가 위의 한 줄로 정해진다.

들어오는 값의 표준편차가 $1$ 이고 가중치를 $\mathrm N(0,\ s^2)$ 에서 뽑으면, 나가는 값의
분산은 $n s^2$ 이다. 층을 지날 때마다 표준편차가 $s\sqrt n$ 배씩 곱해진다는 뜻이므로, 이
값이 $1$ 이 아니면 층을 쌓을수록 **기하급수적으로** 커지거나 작아진다. $1$ 로 만드는 $s$ 는
하나뿐이다.

$$
s\sqrt n=1\iff s=\frac{1}{\sqrt n}
$$

폭이 $256$ 인 층으로 확인해 보자.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 256                                   # 한 층의 폭
x = rng.normal(0, 1, (20000, n))          # 들어오는 값 — 표준편차 1

# 정리 1 과 같은 셈 : a_i 배 해서 더하면 분산은 sum a_i^2 * sigma^2
for sd_w in (0.1, 1 / np.sqrt(n), 0.2):
    w = rng.normal(0, sd_w, n)            # 가중치 하나하나도 정규분포에서 뽑는다
    out = x @ w                           # 가중합 — 정규분포의 선형결합 성질
    pred = np.sqrt((w ** 2).sum())        # 예측: sqrt(sum a_i^2) * 1
    print(f"가중치 표준편차 {sd_w:.4f}  →  나온 값의 표준편차 {out.std():.4f}"
          f"   (예측 {pred:.4f})")

print("\n층을 10 개 쌓으면 — 들어올 때의 표준편차를 1 로 두고")
for name, sd_w in [("0.1 로 고정", 0.1), ("1/sqrt(n) 로", 1 / np.sqrt(n)), ("0.2 로 고정", 0.2)]:
    h = rng.normal(0, 1, (4000, n))
    track = []
    for _ in range(10):
        h = h @ rng.normal(0, sd_w, (n, n))
        track.append(h.std())
    shown = "  ".join(f"{v:9.3g}" for v in track[::3])
    print(f"  {name:12} 1·4·7·10 번째 층: {shown}")
```

출력:

```text
가중치 표준편차 0.1000  →  나온 값의 표준편차 1.5373   (예측 1.5489)
가중치 표준편차 0.0625  →  나온 값의 표준편차 1.0246   (예측 1.0254)
가중치 표준편차 0.2000  →  나온 값의 표준편차 2.7852   (예측 2.7937)

층을 10 개 쌓으면 — 들어올 때의 표준편차를 1 로 두고
  0.1 로 고정     1·4·7·10 번째 층:       1.6        6.5       26.6        108
  1/sqrt(n) 로  1·4·7·10 번째 층:     0.996      0.987      0.983      0.976
  0.2 로 고정     1·4·7·10 번째 층:      3.19        104   3.39e+03    1.1e+05
```

위의 세 줄은 그 예측이 $1\%$ 안쪽으로 맞는다는 확인이다($n=256$ 이므로
$\frac1{\sqrt n}=0.0625$ 다). 아래가 이 상자의 요점이다. 가중치 표준편차를 $0.1$ 로 잡으면
한 층마다 $0.1\times\sqrt{256}=1.6$ 배씩 커져 열 층 뒤에 $1.6^{10}\approx110$ 이 되고, $0.2$ 로
잡으면 $3.2$ 배씩 커져 $10^5$ 을 넘는다. 반대로 더 작게 잡으면 같은 속도로 $0$ 을 향해
사그라든다. $\frac1{\sqrt n}$ 일 때만 열 층을 지나도 $0.976$ 으로 제자리다.

그러니 「$\sqrt n$ 으로 나눈다」는 규칙은 경험에서 나온 요령이 아니라 **정리 1 을 떠받치는
그 셈을 $1$ 로 맞춘 것**이다. 표본평균이 $\sqrt n$ 으로 좁아지는 것과 같은 산술이다. 값이 커지면 계산이 넘치고 작아지면 신호가 사라져 학습이 멈추므로,
깊은 망을 세우는 일은 이 한 줄을 지키는 데서 시작한다.

다만 이 셈에는 조건이 있었다 — 더하는 값들이 **서로 독립(적어도 무상관)**이어야 분산이 그냥 더해진다.
층을 지나며 값들이 서로 닮아 가면 그 조건이 깨지고 위의 셈도 어긋난다. 초기화가 보증하는
것은 **첫 걸음**까지이고, 학습이 진행된 뒤의 값에 대해서는 이 셈이 더 이상 그대로 서 주지
않는다.

</div>

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span> $X_1, \ldots, X_{25} \overset{\text{iid}}{\sim} N(100, 16)$일 때 $P(\bar{X} > 102)$를 구하라.

</div>

??? success "풀이"
    여기서 $\mu = 100$, $\sigma^2 = 16$, $n = 25$이다.

    $$
    \bar{X} \sim N\!\left(100, \frac{16}{25}\right) = N(100,\; 0.64)
    $$

    표준화하면 이렇게 된다.

    $$
    Z = \frac{102 - 100}{\sqrt{0.64}} = \frac{2}{0.8} = 2.5
    $$

    $$
    P(\bar{X} > 102) = P(Z > 2.5) = 1 - \Phi(2.5) \approx 1 - 0.9938 = 0.0062
    $$


---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span> 어떤 기계가 병에 평균 500 ml, 표준편차 4 ml로 내용물을 채우며 충전량은 정규분포를 따른다. 품질관리에서 병 16개를 표본으로 뽑는다. 표본평균이 목표치에서 2 ml 이내일 확률은?

</div>

??? success "풀이"
    $n = 16$이고 $X_i \sim N(500, 16)$이라 하자.

    $$
    \bar{X} \sim N\!\left(500, \frac{16}{16}\right) = N(500, 1)
    $$

    $Z = (\bar{X} - 500)/1$일 때 $P(498 < \bar{X} < 502) = P(-2 < Z < 2)$를 구하면 된다.

    $$
    P(-2 < Z < 2) = \Phi(2) - \Phi(-2) = 2\Phi(2) - 1 \approx 2(0.97725) - 1 = 0.9545
    $$

    표본평균이 목표치에서 2 ml 이내일 확률은 약 95.45%이다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span> $X \sim N(\mu_X, \sigma_X^2)$와 $Y \sim N(\mu_Y, \sigma_Y^2)$가 독립이면 $aX + bY \sim N(a\mu_X + b\mu_Y,\; a^2\sigma_X^2 + b^2\sigma_Y^2)$임을 증명하라.

</div>

??? success "풀이"
    $W = aX + bY$라 하자. $W$의 MGF는 이렇게 된다.

    $$
    M_W(t) = E[e^{t(aX + bY)}] = E[e^{taX}] \cdot E[e^{tbY}]
    $$

    이며 인수분해에는 독립성(independence)을 사용했다. 정규분포의 MGF를 대입하면 이렇게 된다.

    $$
    M_W(t) = \exp\!\left(a\mu_X t + \frac{a^2\sigma_X^2 t^2}{2}\right) \cdot \exp\!\left(b\mu_Y t + \frac{b^2\sigma_Y^2 t^2}{2}\right)
    $$

    $$
    = \exp\!\left((a\mu_X + b\mu_Y)t + \frac{(a^2\sigma_X^2 + b^2\sigma_Y^2)t^2}{2}\right)
    $$

    이는 $N(a\mu_X + b\mu_Y,\; a^2\sigma_X^2 + b^2\sigma_Y^2)$의 MGF이다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span> 모집단이 정규일 때는 중심극한정리(central limit theorem)가 필요 없지만 모집단이 지수분포(exponential distribution)나 균등분포일 때는 필수적인 이유를 설명하라. 정규가 아닌 경우 $n$이 커지면 표집분포에서 무엇이 달라지는가?

</div>

??? success "풀이"
    모집단이 정규이면 독립인 정규확률변수의 선형결합이 정규이므로 모든 $n$에서 $\bar{X}$가 정확히 정규분포이다. 이는 정규분포 MGF의 직접적인 성질이다(같은 말로, 정규분포는 합성곱에 대해 닫혀 있다 — 독립인 정규확률변수를 더하면 다시 정규다).

    정규가 아닌 모집단(예: 지수분포, 균등분포(uniform distribution))에서는 유한한 $n$에 대해 $\bar{X}$가 정확히 정규분포가 **아니다**. 그 분포는 $n$과 구체적인 모집단 모양에 의존한다. 다만 모분산이 유한하면(두 분포 모두 그렇다) $n \to \infty$일 때 중심극한정리가 표준화된 $\bar{X}$의 $N(0,1)$로의 분포수렴을 보장한다.

    정규가 아닌 모집단에서 $n$이 커지면 이렇게 된다.

    - 표집분포가 더 대칭이 된다(왜도가 $\gamma_1/\sqrt{n}$로 감소한다).
    - 초과첨도가 ($1/n$의 비율로) 0을 향해 줄어든다.
    - 모양이 점점 정규분포에 가까워진다.

    수렴 속도는 모집단이 얼마나 "정규가 아닌지"에 달려 있다. 심하게 치우쳤거나 꼬리가 두꺼운 모집단은 더 큰 $n$을 요구한다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span> 위의 모의실험 코드에서 $n$을 5에서 100으로 늘려라. 히스토그램 위에 이론적 밀도 $N(0, 1/100)$을 겹쳐 그리고, 10,000개 표본평균의 경험적 표준편차가 $1/\sqrt{100} = 0.1$에 가까운지 확인하라.

</div>

??? success "풀이"
    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import stats

    np.random.seed(1)
    population = np.random.normal(loc=0, scale=1, size=10_000)

    sample_means = [
        np.mean(np.random.choice(population, size=100, replace=False))
        for _ in range(10_000)
    ]

    empirical_se = np.std(sample_means)
    theoretical_se = 1 / np.sqrt(100)

    print(f"Theoretical SE: {theoretical_se:.4f}")
    print(f"Empirical SE:   {empirical_se:.4f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(sample_means, bins=60, density=True, alpha=0.5, label="Simulated")
    x = np.linspace(-0.5, 0.5, 200)
    ax.plot(x, stats.norm.pdf(x, 0, theoretical_se), "r--", lw=2,
            label=f"N(0, {theoretical_se**2:.4f})")
    ax.legend()
    ax.set_title("Sampling Distribution of X-bar (n = 100)")
    plt.show()
    ```

    출력:

    ```
    Theoretical SE: 0.1000
    Empirical SE:   0.0993
    ```

    ![X̄ 의 표집분포 (n = 100)](./img/xbar_normal_206.png)

    경험적 표준오차가 0.1에 가깝게 나오고 히스토그램이 $N(0, 0.01)$ 밀도와 사실상 완벽하게 일치하여 정확한 정규성 결과를 확인해 준다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
$\sigma = 4$인 정규모집단에서 $P(|\bar X - \mu| < 1) \ge 0.95$가 되려면 표본이 몇 개 필요한가? 허용오차를 0.5로 줄이면 어떻게 되는가?

</div>

??? success "풀이"
    $\bar X \sim N(\mu, \sigma^2/n)$이므로

    $$
    P(|\bar X-\mu| < 1) = P\!\left(|Z| < \frac{1}{\sigma/\sqrt n}\right) \ge 0.95 \iff \frac{\sqrt n}{4} \ge 1.96
    $$

    이다. 따라서 $\sqrt n \ge 7.84$, 즉 $n \ge 61.47$이므로 **$n = 62$** 다.

    허용오차를 0.5로 하면

    $$
    n \ge \left(\frac{1.96 \times 4}{0.5}\right)^2 = (15.68)^2 = 245.9 \implies n = 246
    $$

    이다. 허용오차를 절반으로 줄이는 데 표본이 4배 필요하다.

    일반식은

    $$
    n \ge \left(\frac{z_{1-\alpha/2}\,\sigma}{E}\right)^2
    $$

    이다. 두 가지를 짚어 둔다. 첫째, **반올림이 아니라 올림**이다. $n=61$이면 부등식이 깨진다. 둘째, $\sigma$를 알아야 한다는 점이 실무의 걸림돌이다. 보통은 선행 연구나 예비조사의 $s$를 쓰거나, 범위를 4로 나눈 근사값을 쓴다. $\sigma$ 추정이 불확실하면 여유 있게 잡는 편이 안전하며, 자료를 모으면서 표본크기를 다시 계산하는 순차 설계도 쓰인다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
독립인 두 정규모집단 $N(\mu_1,\sigma_1^2)$, $N(\mu_2,\sigma_2^2)$에서 크기 $n_1$, $n_2$인 표본을 뽑았다. $\bar X_1 - \bar X_2$의 **정확한** 분포를 구하라. 이 결과가 정확한 이유는 무엇인가?

</div>

??? success "풀이"
    각 표본평균이 정확히 정규이고

    $$
    \bar X_1 \sim N\!\left(\mu_1, \frac{\sigma_1^2}{n_1}\right), \qquad \bar X_2 \sim N\!\left(\mu_2, \frac{\sigma_2^2}{n_2}\right)
    $$

    이며 두 표본이 독립이다. 연습문제 3에 따라 독립인 정규확률변수의 선형결합($a=1$, $b=-1$)이 다시 정규이므로

    $$
    \bar X_1 - \bar X_2 \sim N\!\left(\mu_1-\mu_2,\ \frac{\sigma_1^2}{n_1}+\frac{\sigma_2^2}{n_2}\right)
    $$

    이다. **분산은 빼는 것이 아니라 더한다**는 점이 요점이다. 독립인 두 확률변수의 차에서도 불확실성은 쌓인다.

    **정확한 이유.** 두 단계 모두에서 근사를 쓰지 않았다. 표본평균의 정규성이 정확하고(정리 1), 정규확률변수의 선형결합이 다시 정규인 것도 정확하다. 표본크기가 2여도 성립한다.

    $\sigma_1, \sigma_2$를 모르면 사정이 달라진다. $s_1, s_2$로 대신하면 분모가 확률변수가 되고, 두 분산이 같다는 가정을 두면 합동분산(pooled variance)으로 정확한 $t_{n_1+n_2-2}$를 얻지만, 다르면 정확한 분포가 알려져 있지 않다(베렌스–피셔 문제). 그래서 웰치의 근사를 쓴다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
같은 양 $\mu$를 정밀도가 다른 세 기계로 한 번씩 재어 $X_i \sim N(\mu, \sigma_i^2)$를 얻었다. 가중평균 $\sum_i w_iX_i$($\sum w_i = 1$) 가운데 분산을 최소로 하는 가중치를 구하고, $\sigma = (1, 2, 4)$일 때 값을 계산하라.

</div>

??? success "풀이"
    독립이므로

    $$
    \operatorname{Var}\!\left(\sum_i w_iX_i\right) = \sum_i w_i^2\sigma_i^2
    $$

    이다. 제약 $\sum w_i = 1$ 아래에서 라그랑주 승수법을 쓰면 $2w_i\sigma_i^2 = \lambda$이므로

    $$
    w_i \propto \frac{1}{\sigma_i^2}, \qquad w_i = \frac{1/\sigma_i^2}{\sum_j 1/\sigma_j^2}
    $$

    이다. 이때의 최소분산은

    $$
    \operatorname{Var} = \frac{1}{\sum_j 1/\sigma_j^2}
    $$

    이다.

    **수치.** $\sigma^2 = (1, 4, 16)$이므로 정밀도가 $(1, 0.25, 0.0625)$이고 합이 $1.3125$다.

    $$
    w = \left(\frac{1}{1.3125},\ \frac{0.25}{1.3125},\ \frac{0.0625}{1.3125}\right) = (0.762,\ 0.190,\ 0.048)
    $$

    최소분산은 $1/1.3125 = 0.762$로, 가장 좋은 기계 하나만 쓸 때의 분산 1보다 작다.

    **읽는 법.** **가중치가 정밀도(분산의 역수)에 비례한다.** 정밀도가 더해진다는 것이 핵심이며, 나쁜 관측값도 버리지 않고 작은 가중치로 포함하는 것이 언제나 이득이다. 위에서 세 번째 기계는 가중치가 5%에 불과하지만 그 5%가 분산을 0.800에서 0.762로 낮춘다.

    같은 구조가 여러 곳에서 나타난다. 표본크기가 다른 여러 연구를 합치는 메타분석의 역분산 가중, 베이즈 갱신에서 사전평균과 표본평균을 정밀도로 가중하는 것, 칼만 필터의 예측값과 관측값 결합이 모두 이 공식이다. 가중최소제곱에서 $w_i = 1/\sigma_i^2$을 쓰는 것도 마찬가지다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
보기 1의 코드는 크기 10,000인 모집단에서 `replace=False`로 표본을 뽑는다. 그러면 관측값이 엄밀히는 독립이 아닌데, 이론적 결과를 그대로 써도 되는가? 불일치의 크기를 계산하라.

</div>

??? success "풀이"
    비복원추출이면 관측값들이 음으로 상관되므로 엄밀히는 독립이 아니고, 표본평균의 분산에 **유한모집단 수정계수**가 붙는다.

    $$
    \operatorname{Var}(\bar X) = \frac{\sigma^2}{n}\cdot\frac{N-n}{N-1}
    $$

    $N = 10{,}000$, $n = 5$이면

    $$
    \frac{N-n}{N-1} = \frac{9995}{9999} = 0.9996
    $$

    이므로 분산이 $0.2$ 대신 $0.19992$, 표준오차가 $0.44721$ 대신 $0.44712$다. 넷째 자리에서 어긋나며, 10,000번 모의실험의 몬테카를로 오차(표준오차의 약 0.7%)에 완전히 묻힌다. **그대로 써도 된다.**

    한 가지 더 짚을 점이 있다. 이 코드의 "모집단"은 $N(0,1)$에서 뽑은 유한한 10,000개이므로 그 자체의 평균과 표준편차가 정확히 0과 1이 아니다. 실제로 표본평균의 평균은 모평균 $0$이 아니라 그 유한 모집단의 평균으로 수렴한다. 그 차이 역시 $1/\sqrt{10000} = 0.01$ 규모라 눈에 띄지 않는다.

    **일반 규칙.** $n/N \le 0.05$이면 수정계수를 무시해도 좋다. 여기서는 $5/10000 = 0.0005$로 한참 아래다. 반대로 유한모집단에서 큰 비율을 뽑는 조사(학급 30명 중 20명)라면 반드시 보정해야 하며, 그러지 않으면 표준오차를 과대평가해 불필요하게 넓은 구간을 보고하게 된다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
$\sigma^2$이 알려진 정규모집단에서 $\bar X$가 $\mu$의 **최소분산불편추정량**임을 설명하라. 크라메르–라오 하한과 완비충분통계량, 두 가지 길로 논하라.

</div>

??? success "풀이"
    **길 1 — 크라메르–라오 하한.** 관측값 하나의 로그밀도는

    $$
    \ln f(x;\mu) = -\frac{(x-\mu)^2}{2\sigma^2} + \text{상수}
    $$

    이고 $\partial\ln f/\partial\mu = (x-\mu)/\sigma^2$이므로 피셔 정보량이

    $$
    I(\mu) = E\left[\left(\frac{X-\mu}{\sigma^2}\right)^2\right] = \frac{1}{\sigma^2}
    $$

    이다. 정규족은 지지집합이 $\mu$에 의존하지 않고 미분과 적분의 순서를 바꿀 수 있어 크라메르–라오 부등식의 정칙 조건을 만족한다. $n$개 표본에서는 $nI(\mu) = n/\sigma^2$이고, 불편추정량(unbiased estimator)의 분산에 대한 하한이

    $$
    \operatorname{Var}(\hat\mu) \ge \frac{1}{nI(\mu)} = \frac{\sigma^2}{n}
    $$

    이다. $\operatorname{Var}(\bar X) = \sigma^2/n$으로 **하한을 정확히 달성**하므로 $\bar X$가 최소분산불편추정량이다.

    등호가 성립하는 조건은 점수함수(score function, 로그가능도 $\ell$을 모수로 미분한 것)가 $(\hat\theta-\theta)$에 비례하는 것인데, 여기서는

    $$
    \frac{\partial\ell}{\partial\mu} = \frac{n(\bar x-\mu)}{\sigma^2}
    $$

    로 정확히 그 꼴이다. 이런 일이 일어나는 것은 지수족에서 충분통계량(또는 그 일차함수)으로 그 기댓값을 추정할 때뿐이다.

    **길 2 — 레만–셰페 정리.** 가능도를 인수분해하면

    $$
    L(\mu) \propto \exp\!\left(\frac{n\mu\bar x}{\sigma^2} - \frac{n\mu^2}{2\sigma^2}\right)
    $$

    로 자료가 $\bar x$를 통해서만 들어오므로, 피셔–네이만 인수분해 정리에 의해 $\bar X$가 $\mu$에 대한 **충분통계량**이다. 또 정규분포는 완비지수족이므로 $\bar X$가 **완비**이기도 하다(완비란 $\bar X$의 함수 가운데 기댓값이 모든 $\mu$에서 $0$인 것이 $0$뿐이라는 뜻으로, 같은 기댓값을 갖는 $\bar X$의 함수가 둘일 수 없게 한다).

    레만–셰페 정리에 따르면 완비충분통계량의 함수이면서 불편인 추정량은 유일한 최소분산불편추정량이다. $E[\bar X] = \mu$이므로 $\bar X$가 그것이다. $\square$

    **두 길의 차이.** 크라메르–라오는 하한을 제시하고 그것이 달성되는지를 확인하는 방식이라, 하한이 달성되지 않는 문제에서는 결론을 내지 못한다. 레만–셰페는 하한과 무관하게 최적성을 직접 증명하므로 더 일반적이다. 예컨대 $\text{Uniform}(0,\theta)$에서 $\frac{n+1}{n}X_{(n)}$이 최소분산불편추정량임은 레만–셰페로만 보일 수 있다.

---

## 정리하며

**몇 개가 필요한가? 두 개로도 되는가?** 두 개로도 되고, 하나로도 된다. 정규분포를 따르는 독립인 값들을 더하면 언제나 정확히 정규분포이기 때문이다. 표본크기는 모양을 바꾸지 않고 폭만 줄인다. 다만 이 답은 모집단이 정말 정규일 때의 것이고, 표본 두 개로는 그것을 확인할 수 없다.

모집단이 정규이면 $\bar X\sim N(\mu,\sigma^2/n)$이 모든 $n$에서 **정확**하다. 근사가 아니다. 이유는 정규분포가 덧셈에 대해 닫혀 있기 때문이며, 적률생성함수를 곱해 보면 한 줄로 나온다(3장). 중심극한정리가 "$n$이 커지면"이라고 말하는 것과 달리 여기에는 아무 조건이 없어서 $n=2$에서도 그대로 성립한다.

이 쪽에서 가져갈 것은 바로 그 무조건성이다. $t$ 검정도, $t$ 신뢰구간도, 분산분석도 모두 정규모집단 가정 위에서 정확한 분포를 갖는다. 고전적 추론이 이토록 깔끔한 것은 정규성이라는 가정 하나를 빌려 왔기 때문이고, 그 가정이 깨지면 모든 것이 근사로 내려앉는다.

정규분포가 빌려주는 것이 하나 더 있다. $\bar X$와 $S^2$이 **독립**이라는 성질인데, 이것 역시 정규분포에서만 성립한다. $t$ 통계량의 분자와 분모가 독립이 되는 근거가 여기이며, 다른 어떤 분포도 이 성질을 갖지 않는다.

다음 쪽 **[베르누이 모집단](xbar_bernoulli.md)**으로 넘어간다. 모집단이 0과 1뿐인 극단적인 경우이며, 표본평균이 곧 표본비율이 된다.
