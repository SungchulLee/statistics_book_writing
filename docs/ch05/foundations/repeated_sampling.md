# 반복추출 개념

## 개요

앞에서는 다섯 명 가운데 둘을 뽑는 열 가지 표본을 모두 적었다. 모집단이 크면 그렇게 할 수 없다. 20세 남자 가운데 $25$ 명을 뽑아 키의 평균을 내는 일을 되풀이하면 $169.6$, $173.0$, $169.5$ 처럼 뽑을 때마다 다른 값이 나온다.

**그 값들은 어떤 모양으로 흩어지는가? 모집단의 모양을 닮는가?**

답을 얻는 방법은 원리만 보면 단순하다. 같은 모집단에서 같은 크기의 표본을 뽑아 통계량을 계산하는 일을 끝없이 반복하고, 그렇게 쌓인 값들이 이루는 분포를 보면 된다. 그 분포를 통계량의 **표집분포**라 부른다. 그림의 오른쪽 끝에 모이는 것이 그것이다.

![같은 모집단에서 반복해 뽑으면 추정값이 쌓이고, 그 쌓인 것이 표집분포로 드러난다](./img/repeated_sampling_loop.png)

왼쪽이 그 반복이다. **모집단은 하나이고 달라지는 것은 뽑히는 표본뿐이다.** 같은 크기 $n = 25$로 뽑을 때마다 추정값 $\hat\theta(\mathbf{x}_k)$이 하나씩 나오고, 그 값들이 초록 괄호 안에 쌓인다.

오른쪽은 쌓인 값들이 이루는 분포다. $k = 10$일 때는 막대 몇 개가 흩어져 있을 뿐이라 모양이라 할 것이 없다. $k = 200$이면 가운데가 두툼해지는 것이 보이고, $k = 20{,}000$에 이르면 매끄러운 종 모양이 드러난다. **표집분포는 원래 거기 있었고 반복이 그것을 드러낸 것뿐이다.**

첨자 $k$가 **몇 번째 표본인가**를 세는 번호라는 점에 주의할 것. 표본 하나에 들어 있는 관측값의 개수, 곧 표본크기는 $n$으로 쓰며 이 책 전체에서 그렇다. 여기서는 $n$을 고정해 두고 같은 크기의 표본을 계속 다시 뽑는 중이다. 뽑기를 몇 번 반복하느냐는 표집분포를 얼마나 선명하게 그려 내느냐를 정할 뿐이고, 표집분포 자체의 모양은 모집단과 $n$이 정한다. 이 구별이 다음 절에서 다시 중요해진다.

이 그림 하나가 추론통계학 전체를 지탱한다. 표본에서 얻은 값으로 모평균이나 모분산을 추정할 수 있는 것도, 그 추정이 얼마나 정밀한지를 표준오차로 잴 수 있는 것도, 신뢰구간을 그리고 가설검정으로 판단을 내릴 수 있는 것도 모두 통계량이 어떻게 흩어지는지를 알기 때문이다. 표집분포를 모르면 손에 쥔 숫자 하나가 얼마나 믿을 만한지 말할 길이 없다.

---

## 1. 이름이 닮은 세 분포

바로 여기서 독자가 가장 자주 걸려 넘어진다. 이름이 서로 닮은 분포가 셋 있는데 가리키는 대상이 전혀 다르기 때문이다. 하나씩 짚어 보자.

첫째는 **모집단분포**(population distribution)다. 모집단에 속한 개체들이 어떤 값을 어떤 비율로 갖는지를 나타낸다. 전국 성인 남성의 키가 어떻게 퍼져 있는가가 이것이다. 우리가 표본을 뽑든 말든 그 자리에 있고, 몇 번을 뽑아도 변하지 않으며, 그리고 우리는 이것을 직접 보지 못한다.

둘째는 **표본분포**(sample distribution)다. 실제로 뽑아 온 값 $n$개가 이루는 분포이며, 히스토그램을 그릴 수 있는 것은 오직 이것뿐이다. 이 층을 **식으로** 다룰 때는 **경험분포**(empirical distribution) $\hat F_n$ 이라 부른다 — 관측값마다 확률 $1/n$ 을 얹은 분포이고, 그 누적분포함수(cumulative distribution function)는 자료점마다 $1/n$ 씩 뛰는 계단함수다. **두 이름이 같은 것을 가리킨다.** 세 층을 견주는 자리에서는 「표본분포」, 글리벤코–칸텔리 정리나 [KS](../../glossary.md#ks) 검정이나 부트스트랩(bootstrap) 대입처럼 $\hat F_n$ 을 식에 넣는 자리에서는 「경험분포」를 쓴다. 연습문제 7 의 부트스트랩이 그 이름으로 다시 나온다.

셋째가 **표집분포**(sampling distribution)다. 여기서 뽑히는 것은 개체가 아니라 **표본 전체**다. 같은 크기의 표본을 무한히 반복해 뽑고 그때마다 통계량 하나를 계산한다고 할 때, 그 통계량들이 이루는 분포가 표집분포다. 따라서 표집분포에서 점 하나는 관측값 하나가 아니라 **표본 하나**에 대응한다. 앞의 둘과 층이 다른 지점이 바로 여기다.

![모집단분포, 표본분포, 표집분포를 나란히 놓은 그림](./img/three_distributions.png)

위쪽 줄이 앞 절의 흐름 그대로다. 모집단에서 표본을 뽑고, 표본에서 추정값을 계산한다. **아래로 내린 화살표가 각 단계에 붙어 있는 분포를 가리킨다.** 세 분포가 서로 다른 단계에 사는 것이지 같은 것의 다른 이름이 아니다.

가로축을 셋 다 $150$–$190$으로 맞춰 두었으므로 **폭을 곧바로 견줄 수 있다.** 왼쪽 둘은 산포가 $\sigma = 6$으로 비슷한데, 오른쪽만 $\sigma/\sqrt n = 1.2$로 다섯 배 좁다. 같은 자료에서 나온 분포인데도 그렇다. 가운데 칸 아래에 찍힌 눈금 $25$개가 실제로 뽑아 온 값이며, **셋 가운데 히스토그램을 그릴 수 있는 것은 이것뿐이다.**

**표기는 모자로 가른다.** 경험분포함수(empirical distribution function)는 $\hat F_n$ 으로 적는다 — **모자가 자료 층의 표시다.** 모자 없는 $F_n$ 은 책의 다른 자리에서 다른 것을 가리킨다. 3.5절 [베리–에센 정리](../../ch03/limits/berry_esseen.md)의 $F_n$ 은 $\bar X$ 를 표준화한 것의 누적분포함수이고, 15.2절 [일표본 카이제곱 분산 검정](../../ch15/chi_square_test/chi_square_variance.md)의 $F_k$ 는 $\chi^2_k$ 의 누적분포함수여서 아래첨자가 자유도다. 세 자리의 식이 $\sup_x\lvert \cdot - \cdot\rvert$ 꼴로 닮아 보이므로 모자를 보고 가려야 한다.

셋의 관계를 한 문장으로 줄이면 이렇다. **관측되는 것은 둘째뿐이고, 알고 싶은 것은 첫째이며, 그 사이를 이어 주는 것이 셋째다.** 표집분포는 현실에서 한 번도 관측되지 않는다. 표본을 무한히 반복해 뽑는 일은 실제로 일어나지 않기 때문이다. 그런데도 그것을 계산할 수 있고, 계산할 수 있기 때문에 하나뿐인 표본으로 모집단을 말할 수 있다.

퍼진 정도를 견주어 보면 층의 차이가 더 분명해진다. 모집단의 표준편차가 $\sigma$이면 한 표본 안의 값들도 대체로 그만큼 퍼져 있다. 그런데 표본평균들이 퍼진 정도는 $\sigma/\sqrt n$이어서 $n$이 커질수록 좁아진다. 같은 자료를 두고도 "개별 값이 얼마나 흩어져 있는가"와 "평균이 얼마나 흔들리는가"의 답이 다른 것이며, 5.4절에서 표준편차와 표준오차를 굳이 갈라 부르는 이유가 이것이다.

위 그림은 모집단을 정규분포로 두고 그린 것이다. 이어지는 세 모의실험은 **모집단의 모양만 바꾸어** 같은 일을 반복한다. 구조는 모두 같다. 위 칸에 모집단분포를, 가운데 칸에 표본 하나를 점으로, 아래 칸에 표본평균(sample mean) 1만 개의 히스토그램을 그린다. 바뀌는 것은 오직 모집단의 모양뿐이다.

---

## 2. 평평한 모집단에서 시작한다

왜도(skewness)가 $0$ 인, 가장 반듯한 모집단부터 본다. 0과 1 사이에 고르게 퍼진 균등분포다.

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 균등 모집단에서 반복추출. $\text{Uniform}(0,1)$에서 뽑아 만든 모집단 1만 개에서 $n = 5$씩 비복원으로 뽑아 표본평균을 계산하는 일을 1만 번 반복한다.

**(1)** $\bar X$의 평균과 표준편차가 얼마가 되어야 하는지 이론으로 적으시오.

**(2)** 모의실험으로 (1)을 확인하고, 맨 아래 칸의 히스토그램이 왜 모집단처럼 평평하지 않은지 설명하시오.

</div>

??? success "풀이"

    **(1) 이론값.** $\text{Uniform}(0,1)$은 $\mu = 1/2$이고

    $$
    \sigma^2 = \frac{1}{12}, \qquad \sigma = \frac{1}{\sqrt{12}} = 0.28868
    $$

    이다. $\bar X$의 중심과 폭은 모집단의 **모양과 무관하게** 정해진다.

    $$
    E[\bar X] = \mu = 0.5, \qquad
    \operatorname{sd}(\bar X) = \frac{\sigma}{\sqrt{n}} = \frac{1}{\sqrt{60}} = 0.12910
    $$

    비복원으로 뽑으므로 엄밀하게는 표준편차에 유한모집단 수정계수(finite population correction) $\sqrt{(N-n)/(N-1)}$ 이 붙지만(연습문제 4) $\sqrt{(10000-5)/9999} = 0.9998$이라 보이지 않는다.

    모양은 다르다. 균등분포(uniform distribution)는 왜도가 0이라 $\bar X$도 대칭이고, 다섯 개의 합은 어윈–홀(Irwin–Hall) 분포(균등 확률변수 합의 분포로, 밀도가 4차 조각별 다항식이다)를 따라서 $n = 5$만으로도 이미 종 모양에 가깝다. 아래 연습문제 10이 이 분포를 정규근사와 견준다.

    **(2) 모의실험.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 같은 결과가 다시 나오도록 난수 시드를 고정한다.
    np.random.seed(1)

    # 모집단 크기, 표본크기, 반복 횟수를 정한다.
    sample_size = 5        # Size of a single random sample
    n_samples = 10_000     # Number of samples to draw for the sampling distribution
    n_population = 10_000  # Size of the population to simulate

    def plot_distributions():
        """
        Generates a plot showing the population distribution, sample distribution,
        and sampling distribution.
        """
        # 균등분포에서 큰 모집단을 만든다. 1만 개면 사실상 무한 모집단으로 본다.
        population = np.random.uniform(size=(n_population,))

        # 모집단에서 표본 하나를 뽑는다. 가운데 패널에 그릴 자료다.
        single_sample = np.random.choice(population, size=sample_size, replace=False)

        # 같은 일을 여러 번 반복하며 그때마다 표본평균을 기록한다.
        sample_means = [
            np.mean(np.random.choice(population, size=sample_size, replace=False))
            for _ in range(n_samples)
        ]

        # 이론값과 모의값을 나란히 둔다. 비복원으로 뽑으므로 직접 겨냥하는 것은
        # Uniform(0,1) 자체가 아니라 **실현된 유한모집단 1만 개**의 평균과 표준편차다.
        mu_pop, sd_pop = population.mean(), population.std()
        se = sd_pop / np.sqrt(sample_size)
        print(f"Uniform(0,1) 이론   평균 = 0.5000,  sigma/sqrt(n) = {1 / np.sqrt(12 * sample_size):.4f}")
        print(f"실현 모집단 1만 개  평균 = {mu_pop:.4f},  s/sqrt(n)     = {se:.4f}")
        print(f"모의 1만 회         평균 = {np.mean(sample_means):.4f},  표준편차      = {np.std(sample_means, ddof=1):.4f}")
        print(f"모의 평균의 몬테카를로 오차 = {se / np.sqrt(n_samples):.4f}")

        # 세 칸을 위아래로 놓는다. 모집단 → 표본 하나 → 표집분포 순이다.
        fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        # 첫째 칸: 모집단의 모양.
        ax0.hist(population, bins=np.linspace(0, 1, 100))
        ax0.set_title('Population Distribution', fontsize=20)

        # 둘째 칸: 표본 하나를 점으로 흩뿌린다.
        ax1.scatter(single_sample, np.zeros_like(single_sample), s=100)
        ax1.set_title(f'Sample Distribution of {sample_size} Samples', fontsize=20)

        # 셋째 칸: 표본평균들의 히스토그램, 곧 표집분포다.
        ax2.hist(sample_means, bins=np.linspace(0, 1, 100))
        ax2.set_title('Sampling Distribution of $\\bar{X}$', fontsize=20)

        # 축 이름과 간격을 다듬는다.
        for ax in (ax0, ax1, ax2):
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_position('zero')
            ax.set_yticks([])

        plt.tight_layout()
        plt.show()

    if __name__ == "__main__":
        plot_distributions()
    ```

    출력:

    ```
    Uniform(0,1) 이론   평균 = 0.5000,  sigma/sqrt(n) = 0.1291
    실현 모집단 1만 개  평균 = 0.4980,  s/sqrt(n)     = 0.1287
    모의 1만 회         평균 = 0.4993,  표준편차      = 0.1268
    모의 평균의 몬테카를로 오차 = 0.0013
    ```

    ![Population Distribution](./img/repeated_sampling_61.png)

    **세 줄을 세로로 읽는 것이 요령이다.** 가운데 줄이 왜 따로 있는지부터 보자. 모집단은 $\text{Uniform}(0,1)$ 자체가 아니라 거기서 뽑아 **실현된 1만 개**이고, 그 평균이 $0.4980$으로 $0.5$에서 조금 비껴나 있다. 1만 개를 뽑을 때의 표집오차가 $\sigma/\sqrt{10000} = 0.0029$이므로 $0.7$ 표집오차만큼 어긋난 것이다. 비복원추출의 $\bar X$가 겨냥하는 것은 이 $0.4980$이지 $0.5$가 아니다.

    셋째 줄이 둘째 줄을 재현하는지 보면 된다. 모의 평균 $0.4993$은 $0.4980$에서 몬테카를로(Monte Carlo) 오차 $0.0013$의 1배만큼 떨어져 있어 잘 맞는다. 모의 표준편차 $0.1268$은 이론값 $0.1287$보다 $1.5\%$ 작은데, 표준편차 자체의 몬테카를로 오차가 대략 $\mathrm{SE}/\sqrt{2B} = 0.0009$이므로($B = 10{,}000$ 은 반복 횟수다) 두 배쯤 어긋난 셈이다. 반복을 5만 번으로 늘리면 $0.1290$, 20만 번으로 늘리면 $0.1286$이 되어 이론값으로 수렴한다. **체계적 차이가 아니라 몬테카를로 오차다.**

    두 수는 위 블록을 반복 횟수만 바꿔 같은 시드로 다시 돌린 것이다.

    ```python
    for n_big in (50_000, 200_000):
        np.random.seed(1)                                   # 위 블록과 같은 시드, 같은 순서
        population = np.random.uniform(size=(n_population,))
        np.random.choice(population, size=sample_size, replace=False)   # single_sample 몫
        means_big = [
            np.mean(np.random.choice(population, size=sample_size, replace=False))
            for _ in range(n_big)
        ]
        print(f"{n_big:>8,} 번   표준편차 {np.std(means_big, ddof=1):.4f}")
    ```

    출력:

    ```
      50,000 번   표준편차 0.1290
     200,000 번   표준편차 0.1286
    ```

    그림의 세 칸을 위에서 아래로 훑어보라. 모집단은 0과 1 사이에 고르게 퍼진 평평한 모양이고, 가운데의 표본 다섯 개도 그 구간 아무 데나 흩어져 있다. 그런데 맨 아래 칸의 표본평균들은 평평하지도 않고 넓지도 않다. 종 모양이며 $0.5$ 언저리에 $\sqrt{5} = 2.24$배 좁게 모여 있다. **모집단에서 물려받지 않은 모양이 통계량의 층에서 새로 생겨난 것**이고, 중심극한정리(central limit theorem)를 미리 엿보는 셈이다.

---

## 3. 치우친 모집단에서도 같은 일이 일어난다

처음 물음을 더 까다로운 모집단에 던져 본다. 균등분포는 대칭이라 쉬운 상대였을지 모른다. 이번에는 오른쪽으로 길게 늘어진 지수 모집단을 놓고 표본크기를 30으로 키워 본다. 바뀐 것은 이 두 가지뿐이다.

<div class="exbox" markdown>

**보기 2.** <span class="diff easy" title="쉬움"></span> 지수 모집단에서 반복추출. $\text{Exp}(1)$에서 뽑아 만든 모집단 1만 개에서 $n = 30$씩 비복원으로 뽑아 표본평균을 계산하는 일을 1만 번 반복한다.

**(1)** $\bar X$의 평균, 표준편차, **왜도**가 각각 얼마가 되어야 하는지 이론으로 적으시오.

**(2)** 모의실험으로 확인하고, $n = 30$에서 중심극한정리가 "끝났다"고 말할 수 있는지 판정하시오.

</div>

??? success "풀이"

    **(1) 이론값.** $\text{Exp}(1)$은 $\mu = 1$, $\sigma = 1$이므로

    $$
    E[\bar X] = 1, \qquad
    \operatorname{sd}(\bar X) = \frac{1}{\sqrt{30}} = 0.18257
    $$

    이다. 치우친 모집단이어도 이 두 값은 균등 때와 똑같은 공식에서 나온다. **중심과 폭은 모집단의 모양을 전혀 보지 않는다.**

    달라지는 것은 모양이다. 독립인 합의 3차 중심적률은 더해지고 분산도 더해지므로 왜도는 $1/\sqrt{n}$ 배로 줄어든다(아래 연습문제 8).

    $$
    \text{왜도}(\bar X) = \frac{\text{왜도}(X)}{\sqrt{n}} = \frac{2}{\sqrt{30}} = 0.36515
    $$

    $0$이 아니다. 정규분포라면 왜도가 0이어야 하므로, $n = 30$에서 왜도가 **줄기는 했으나 사라지지는 않았다**는 예측이다.

    **(2) 모의실험.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 같은 결과가 다시 나오도록 난수 시드를 고정한다.
    np.random.seed(1)

    # 모집단 크기, 표본크기, 반복 횟수를 정한다.
    sample_size = 30
    n_samples = 10_000
    n_population = 10_000

    def plot_distributions():
        """
        Generates a plot showing the population distribution, sample distribution,
        and sampling distribution for an exponential population.
        """
        # 지수분포에서 큰 모집단을 만든다. 오른쪽으로 길게 늘어진 모양이다.
        population = stats.expon().rvs((n_population,))

        # 모집단에서 표본 하나를 뽑는다. 가운데 패널에 그릴 자료다.
        single_sample = np.random.choice(population, size=sample_size, replace=False)

        # 같은 일을 여러 번 반복하며 그때마다 표본평균을 기록한다.
        sample_means = [
            np.mean(np.random.choice(population, size=sample_size, replace=False))
            for _ in range(n_samples)
        ]

        # 중심·폭·모양을 한 줄씩 맞춰 본다. 기준은 실현된 유한모집단이다.
        mu_pop, sd_pop = population.mean(), population.std()
        se = sd_pop / np.sqrt(sample_size)
        sk_pop = stats.skew(population)
        print(f"Exp(1) 이론        평균 = 1.0000,  sigma/sqrt(n) = {1 / np.sqrt(sample_size):.4f},  왜도 = {2 / np.sqrt(sample_size):.4f}")
        print(f"실현 모집단 1만 개 평균 = {mu_pop:.4f},  s/sqrt(n)     = {se:.4f},  왜도 = {sk_pop / np.sqrt(sample_size):.4f}")
        print(f"모의 1만 회        평균 = {np.mean(sample_means):.4f},  표준편차      = {np.std(sample_means, ddof=1):.4f},  왜도 = {stats.skew(sample_means):.4f}")

        # 세 칸을 위아래로 놓는다. 모집단 → 표본 하나 → 표집분포 순이다.
        fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        # 첫째 칸: 모집단의 모양.
        _, bins, _ = ax0.hist(population, bins=100)
        ax0.set_title('Population Distribution', fontsize=20)

        # 둘째 칸: 표본 하나를 점으로 흩뿌린다.
        ax1.scatter(single_sample, np.zeros_like(single_sample), s=100)
        ax1.set_title(f'Sample Distribution of {sample_size} Samples', fontsize=20)

        # 셋째 칸: 표본평균들의 히스토그램, 곧 표집분포다.
        ax2.hist(sample_means, bins=bins)
        ax2.set_title('Sampling Distribution of $\\bar{X}$', fontsize=20)

        # 축 이름과 간격을 다듬는다.
        for ax in (ax0, ax1, ax2):
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_position('zero')
            ax.set_yticks([])

        plt.tight_layout()
        plt.show()

    if __name__ == "__main__":
        plot_distributions()
    ```

    출력:

    ```
    Exp(1) 이론        평균 = 1.0000,  sigma/sqrt(n) = 0.1826,  왜도 = 0.3651
    실현 모집단 1만 개 평균 = 0.9885,  s/sqrt(n)     = 0.1791,  왜도 = 0.3505
    모의 1만 회        평균 = 0.9869,  표준편차      = 0.1776,  왜도 = 0.3347
    ```

    ![Population Distribution](./img/repeated_sampling_124.png)

    세 줄이 줄줄이 맞는다. 모의 평균 $0.9869$는 실현 모집단의 $0.9885$에서 몬테카를로 오차 $0.0018$의 0.9배만큼 떨어져 있고, 모의 표준편차 $0.1776$도 $0.1791$과 $0.8\%$ 안에서 맞는다. 명목 이론값 $1.0000$과 $0.1826$에서 비껴난 것은 모집단 1만 개를 뽑을 때 들어온 표집오차 $1/\sqrt{10000} = 0.01$ 때문이며, $0.9885$는 그 오차의 1.2배 안에 있다.

    **왜도가 이 보기의 알맹이다.** 모집단의 왜도가 $1.92$였으니 이론은 $1.92/\sqrt{30} = 0.3505$를 예측했고, 모의값은 $0.3347$이 나왔다. 왜도 추정의 몬테카를로 오차가 대략 $\sqrt{6/B} = 0.0245$이므로 $0.65$ 표준오차 차이다. **예측이 맞았다.**

    맨 위 칸의 모집단은 0 근처에 몰려 있고 오른쪽으로 꼬리가 길게 뻗어 누가 보아도 정규분포와 거리가 멀다. 맨 아래 칸의 표본평균들은 겉보기에 종 모양이다. 왜도가 $1.92$에서 $0.33$으로 여섯 배 가까이 씻겨 나갔다. 그러나 **$0$은 아니다.** 눈으로는 정규분포와 구별되지 않아도 꼬리에서는 여전히 어긋나며, 그 차이가 신뢰구간의 포함률에 어떻게 나타나는지를 아래 연습문제 8이 다룬다. $n = 30$은 중심극한정리가 작동하기 시작한 지점이지 끝난 지점이 아니다.

---

## 4. 값이 둘뿐인 모집단에서도 마찬가지다

마지막으로 연속도 아닌 모집단을 보자. 값이 0과 1 둘밖에 없고 1이 나올 확률이 0.3인 베르누이 모집단이다. 앞의 두 경우보다 모집단과 정규분포의 거리가 더 멀어 보인다.

<div class="exbox" markdown>

**보기 3.** <span class="diff easy" title="쉬움"></span> 베르누이 모집단에서 반복추출. $\text{Bernoulli}(0.3)$에서 뽑아 만든 모집단 1만 개에서 $n = 30$씩 비복원으로 뽑아 표본평균을 계산하는 일을 1만 번 반복한다.

**(1)** $\bar X$의 평균, 표준편차, 왜도를 이론으로 적고, $\bar X$가 **가질 수 있는 값**이 무엇인지 쓰시오.

**(2)** 모의실험으로 확인하고, 앞의 두 보기와 달리 끝까지 남는 것이 무엇인지 말하시오.

</div>

??? success "풀이"

    **(1) 이론값.** $\text{Bernoulli}(p)$는 $\mu = p$, $\sigma^2 = p(1-p)$이므로 $p = 0.3$에서 $\sigma = \sqrt{0.21} = 0.45826$이고

    $$
    E[\bar X] = 0.3, \qquad
    \operatorname{sd}(\bar X) = \sqrt{\frac{p(1-p)}{n}} = \sqrt{\frac{0.21}{30}} = 0.08367
    $$

    이다. 베르누이의 왜도는

    $$
    \text{왜도}(X) = \frac{1-2p}{\sqrt{p(1-p)}} = \frac{0.4}{0.45826} = 0.87287
    $$

    이므로 $\text{왜도}(\bar X) = 0.87287/\sqrt{30} = 0.15936$이다. 지수 때의 $0.365$보다 작으니 모양은 더 빨리 정규에 다가간다.

    그런데 **모집단의 성질 하나는 공식으로 지워지지 않는다.** 표본 30개가 모두 0 아니면 1이므로 그 합이 $0, 1, \dots, 30$ 중 하나이고, 따라서

    $$
    \bar X \in \left\{\frac{0}{30}, \frac{1}{30}, \frac{2}{30}, \dots, \frac{30}{30}\right\}
    $$

    이다. 가질 수 있는 값이 31개뿐인 **이산**확률변수다. 정규분포는 연속이므로 이 점에서는 아무리 $n$을 키워도 둘이 같아지지 않는다.

    **(2) 모의실험.**

    ```python
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 같은 결과가 다시 나오도록 난수 시드를 고정한다.
    np.random.seed(1)

    # 모집단 크기, 표본크기, 반복 횟수를 정한다.
    sample_size = 30
    n_samples = 10_000
    n_population = 10_000

    def plot_distributions():
        """
        Generates a plot showing the population distribution, sample distribution,
        and sampling distribution for a Bernoulli population.
        """
        # 베르누이 모집단을 만든다. 값은 0과 1 둘뿐이다.
        population = stats.binom(n=1, p=0.3).rvs((n_population,))

        # 모집단에서 표본 하나를 뽑는다. 가운데 패널에 그릴 자료다.
        single_sample = np.random.choice(population, size=sample_size, replace=False)

        # 같은 일을 여러 번 반복하며 그때마다 표본평균을 기록한다.
        sample_means = [
            np.mean(np.random.choice(population, size=sample_size, replace=False))
            for _ in range(n_samples)
        ]

        # 중심·폭·모양에 더해, 표본평균이 실제로 어떤 값들을 가졌는지도 센다.
        mu_pop, sd_pop = population.mean(), population.std()
        se = sd_pop / np.sqrt(sample_size)
        sk_pop = stats.skew(population)
        print(f"Bernoulli(0.3) 이론 평균 = 0.3000,  sigma/sqrt(n) = {np.sqrt(0.3 * 0.7 / sample_size):.4f},  왜도 = {0.4 / np.sqrt(0.21) / np.sqrt(sample_size):.4f}")
        print(f"실현 모집단 1만 개  평균 = {mu_pop:.4f},  s/sqrt(n)     = {se:.4f},  왜도 = {sk_pop / np.sqrt(sample_size):.4f}")
        print(f"모의 1만 회         평균 = {np.mean(sample_means):.4f},  표준편차      = {np.std(sample_means, ddof=1):.4f},  왜도 = {stats.skew(sample_means):.4f}")
        ks = np.unique(np.round(np.array(sample_means) * sample_size).astype(int))
        print(f"표본평균이 실제로 가진 값은 k/30 꼴,  k = {ks.min()} .. {ks.max()} 의 {len(ks)}가지")

        # 세 칸을 위아래로 놓는다. 모집단 → 표본 하나 → 표집분포 순이다.
        fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        # 첫째 칸: 모집단의 모양.
        _, bins, _ = ax0.hist(population, bins=100)
        ax0.set_title('Population Distribution', fontsize=20)

        # 둘째 칸: 표본 하나를 점으로 흩뿌린다.
        ax1.scatter(single_sample, np.zeros_like(single_sample), s=100)
        ax1.set_title(f'Sample Distribution of {sample_size} Samples', fontsize=20)

        # 셋째 칸: 표본평균들의 히스토그램, 곧 표집분포다.
        ax2.hist(sample_means, bins=10)
        ax2.set_title('Sampling Distribution of $\\bar{X}$', fontsize=20)

        # 축 이름과 간격을 다듬는다.
        for ax in (ax0, ax1, ax2):
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_position('zero')
            ax.set_yticks([])

        plt.tight_layout()
        plt.show()

    if __name__ == "__main__":
        plot_distributions()
    ```

    출력:

    ```
    Bernoulli(0.3) 이론 평균 = 0.3000,  sigma/sqrt(n) = 0.0837,  왜도 = 0.1594
    실현 모집단 1만 개  평균 = 0.2951,  s/sqrt(n)     = 0.0833,  왜도 = 0.1640
    모의 1만 회         평균 = 0.2953,  표준편차      = 0.0831,  왜도 = 0.1288
    표본평균이 실제로 가진 값은 k/30 꼴,  k = 1 .. 18 의 18가지
    ```

    ![Population Distribution](./img/repeated_sampling_188.png)

    **여기서 가운데 줄의 구실이 가장 또렷하게 드러난다.** 모의 평균은 $0.2953$으로 명목값 $0.3$이 아니라 실현 모집단의 $0.2951$과 맞는다. 모의 평균의 몬테카를로 오차가 $0.0833/\sqrt{10000} = 0.0008$이므로 $0.2951$에서는 $0.3$ 표준오차, $0.3$에서는 $6$ 표준오차 떨어져 있다. 모집단 1만 개를 만들 때 1이 $3000$개가 아니라 $2951$개 나왔고, 비복원추출의 $\bar X$는 그 $0.2951$을 겨냥한다. 불일치의 크기 $0.0049$는 모집단을 만들 때의 표집오차 $\sqrt{0.21/10000} = 0.0046$의 1배 남짓이라 그것으로 충분히 설명된다. 표준편차는 $0.0831$로 예측값 $0.0833$과 거의 같고, 왜도는 $0.1288$로 예측값 $0.1640$에서 왜도의 몬테카를로 오차($\approx 0.0245$)의 $1.4$배만큼 떨어져 있다.

    위 칸의 모집단은 막대 두 개가 전부이고, 가운데 칸의 표본 30개도 0 아니면 1이라 점이 두 자리에만 겹쳐 찍힌다. 그런데 아래 칸의 표본평균들은 $0.3$ 근처에 종 모양으로 모여 있다. 여기서도 모집단의 모양은 사라졌다.

    **끝까지 남는 것은 이산성이다.** 1만 번을 돌렸는데 표본평균이 가진 서로 다른 값은 $k/30$ 꼴로 $k = 1$부터 $18$까지 18가지뿐이었다. 그래서 히스토그램이 매끄러운 곡선이 아니라 띄엄띄엄한 막대로 남는다. 평균과 분산과 왜도는 공식이 다스리지만 **값이 놓일 자리는 모집단이 정하며, 중심극한정리는 그것까지 씻어 내지 못한다.** 8.2절 [p의 신뢰구간](../../ch08/one_sample_intervals/ci_p.md)에서 이 이산성이 포함률을 들쭉날쭉하게 만드는 범인으로 다시 나타난다.

---

## 5. 유한모집단에서는 근사가 아니라 정확히 셀 수 있다

지금까지는 컴퓨터로 표본을 1만 번 뽑아 표집분포를 **근사**했다. 그런데 모집단이 아주 작으면 반복해 뽑을 필요조차 없다. 가능한 표본을 빠짐없이 적고 각각의 확률을 붙이면 표집분포가 그대로 나오기 때문이다. 개념을 처음 익힐 때 이만한 방법이 없다.

> **출처:** [Khan Academy — Introduction to Sampling Distributions](https://www.khanacademy.org/math/ap-statistics/sampling-distribution-ap/what-is-sampling-distribution/v/introduction-to-sampling-distributions)

<div class="probox" markdown>

**문제.** <span class="diff easy" title="쉬움"></span> 항아리에 1, 2, 3번이 매겨진 공 세 개가 있다. 모평균은 $\mu = 2$이다. 복원추출로 공 두 개를 뽑아 평균을 구한다. 이 표본평균의 분포, 즉 $\bar{X}$의 표집분포를 구하라.

</div>

??? success "풀이"
    동일한 확률을 갖는 $3^2 = 9$가지 결과가 있다.

    ```python
    import itertools as it
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    def main():
        sample_space = np.array([1, 2, 3])

        # 표본이 아주 작아 **가능한 모든 경우를 다 적을 수 있다.**
        # product(..., repeat=2) 가 복원추출로 두 개를 뽑는 3^2 = 9가지를 만든다.
        # 모의실험이 아니라 완전열거이므로 여기서 얻는 표집분포는 근사가 아니라 정확하다.
        columns = ["first", "second", "average"]
        df = pd.DataFrame(columns=columns)
        for first, second in it.product(sample_space, repeat=2):
            dg = pd.DataFrame([[first, second, (first + second) / 2]], columns=columns)
            df = pd.concat([df, dg], ignore_index=True)
        print(df, end="\n\n")

        fig, ax = plt.subplots(figsize=(12, 3))
        # 표본평균이 1, 1.5, 2, 2.5, 3 다섯 값만 가지므로 구간 경계를
        # 값에서 0.25씩 왼쪽으로 밀어 각 값이 자기 막대 가운데에 오게 한다.
        bins = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]) - 0.25
        ax.hist(df.average, bins=bins, density=True, alpha=0.7)
        ax.set_title(r"Sampling Distribution of $\bar{X}$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.show()

    if __name__ == "__main__":
        main()
    ```

    출력:

    ```
      first second  average
    0     1      1      1.0
    1     1      2      1.5
    2     1      3      2.0
    3     2      1      1.5
    4     2      2      2.0
    5     2      3      2.5
    6     3      1      2.0
    7     3      2      2.5
    8     3      3      3.0
    ```

    ![반복추출 개념](./img/repeated_sampling_256.png)

    표집분포가 가질 수 있는 값은 $\{1.0, 1.5, 2.0, 2.5, 3.0\}$이고 확률은 $\{1/9, 2/9, 3/9, 2/9, 1/9\}$이다. 평균은 $E[\bar{X}] = 2 = \mu$이며, $\bar{X}$가 불편임을 확인해 준다.

<div class="aibox" markdown>

**AI로 보는 통계학 1.** 자료를 섞어 쓰는 일이 괜찮은 까닭

방금 본 완전열거는 **복원**추출이었다. 그런데 이 쪽의 보기 $1$·$2$·$3$ 은 모두 모집단에서
**비복원**으로 뽑아 표본평균을 모았고, 그런데도 표본평균의 평균이 모평균에 그대로 맞았다.
까닭은 하나다 — 되돌려 넣지 않아 자리들이 서로 독립이 아니더라도, **각 자리의 주변분포가
모집단 분포와 같으면 합의 기댓값에는 아무 지장이 없다.**

기계에게 자료를 보여 주며 조금씩 고쳐 나가게 할 때, 자료 전체를 한꺼번에 쓰지 않고 **몇 개씩
묶어서** 쓴다. 자료가 수백만 개이면 전체를 한 번 훑는 것만도 버겁기 때문이다. 그러면 그룹을
어떻게 고를 것인가. 널리 쓰는 방법은 **자료를 한 번 섞어 놓고 앞에서부터 차례로 끊어 쓰는
것**이다.

이것은 되돌려 넣지 않고 뽑는 것이다. 한 그룹 안에 같은 자료가 두 번 들어가지 않으므로
그룹 안의 두 자리는 **서로 독립이 아니다.** 그런데도 이 방법을 쓴다. 위의 한 줄이 그 답이다.

자료가 $N$ 개이고 묶음 크기가 $B$ 일 때, 어느 자리에 어느 자료가 올 확률이 모두 $\frac1N$ 로
같다 — 첫 자리는 정의에서 그렇고, 둘째 자리는 첫 자리가 무엇이었는지로 나누어 더하면
$\sum_{j\ne k}\frac1N\cdot\frac1{N-1}=\frac1N$ 이다. 그러므로 그룹의 평균은 전체 평균을
**편향 없이** 가리킨다. 자료 $12$ 개를 $4$ 개씩 묶어 $40$ 만 번 해 보자.

```python
import numpy as np

rng = np.random.default_rng(0)
N, B, R = 12, 4, 400000                     # 자료 12 개, 한 그룹 4 개, 40 만 번
g = np.array([3., -1., 4., 1., -5., 9., 2., -6., 5., 3., -5., 8.])   # 자료 하나하나의 값
full = g.mean()                             # 우리가 맞히고 싶은 전체 평균

# (1) 한 번 섞어 앞에서 B 개 — 비복원. 이 쪽의 보기들이 쓰는 꼴이다
idx = np.argsort(rng.random((R, N)), axis=1)[:, :B]
without = g[idx].mean(axis=1)

# (2) 매번 되돌려 넣고 B 개 — 복원. 위의 완전열거가 쓴 꼴이다
with_rep = g[rng.integers(0, N, (R, B))].mean(axis=1)

print(f"전체 평균              {full:.4f}")
print(f"비복원 그룹 평균의 평균  {without.mean():.4f}")
print(f"복원   그룹 평균의 평균  {with_rep.mean():.4f}")

var = g.var()                               # 모분산
print(f"\n비복원 그룹 평균의 분산  {without.var():.4f}"
      f"   (식: (σ^2/B)*(N-B)/(N-1) = {var/B*(N-B)/(N-1):.4f})")
print(f"복원   그룹 평균의 분산  {with_rep.var():.4f}"
      f"   (식: σ^2/B = {var/B:.4f})")

# 같은 그룹 안의 두 자리는 독립이 아니다 — 공분산이 음수다
first, second = g[idx[:, 0]], g[idx[:, 1]]
print(f"\n첫 자리의 평균 {first.mean():.4f}, 둘째 자리의 평균 {second.mean():.4f}"
      f"  — 둘 다 전체 평균")
print(f"두 자리의 공분산 {np.cov(first, second)[0,1]:.4f}"
      f"   (식: -σ^2/(N-1) = {-var/(N-1):.4f})")
```

출력:

```text
전체 평균              1.5000
비복원 그룹 평균의 평균  1.4996
복원   그룹 평균의 평균  1.5036

비복원 그룹 평균의 분산  4.0780   (식: (σ^2/B)*(N-B)/(N-1) = 4.0758)
복원   그룹 평균의 분산  5.6066   (식: σ^2/B = 5.6042)

첫 자리의 평균 1.5043, 둘째 자리의 평균 1.4906  — 둘 다 전체 평균
두 자리의 공분산 -2.0796   (식: -σ^2/(N-1) = -2.0379)
```

맨 아래 두 줄이 요점 그대로다. 첫 자리와 둘째 자리의 평균이 **둘 다** 전체 평균이고
(주변분포가 균등하다), 그러면서 둘의 공분산은 $-\dfrac{\sigma^2}{N-1}$ 로 **음수다**(독립이 아니다).
독립이 아닌데도 합의 기댓값에는 지장이 없다는 그 상황이다.

덤이 하나 더 있다. 가운데 두 줄을 보면 **비복원 쪽의 분산이 오히려 작다.** 공분산이 음수라서
같은 자료를 두 번 뽑아 허비하는 일이 없기 때문이고, 줄어드는 비율이 정확히 $\dfrac{N-B}{N-1}$
이다. 이것이 **유한모집단 수정계수**이고, 이 쪽의 보기들에서 모집단 $1$ 만 개에 표본 $5$ 개나
$30$ 개를 뽑았을 때 그 값이 거의 $1$ 이라 눈에 띄지 않았을 뿐이다. 되돌려 넣고 뽑는 것보다
섞어서 쓰는 쪽이 편향도 없고 변동도 작으니, 널리 쓰이는 데에는 까닭이 있는 셈이다.

다만 이 깔끔함은 **그룹 하나**에 대한 이야기다. 한 번 섞어 끝까지 돌면 뒤쪽 그룹은 앞에서
쓰이지 않은 것만 남아, 그룹들끼리는 서로 심하게 얽힌다. 마지막 묶음은 아예 정해져 버린다.
그래서 자료를 한 바퀴 다 쓸 때마다 **다시 섞는다** — 보장되는 것은 한 번 섞은 그 안에서의
균등함까지다.

</div>

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
어떤 모집단의 평균이 100이고 표준편차가 20이다. 표본크기 $n$이 커질 때 (a) $\bar X$의 표집분포의 평균, (b) 표준오차, (c) 하나의 표본평균 $\bar x$는 각각 어떻게 되는가?

</div>

??? success "풀이"
    (a) **표집분포의 평균**은 모든 $n$에 대해 모평균 100이다. 표본크기와 무관하게 표집분포는 $\mu$를 중심으로 하며, $\bar X$는 *불편*이다.

    (b) **표준오차**는 $\sigma/\sqrt n = 20/\sqrt n$이다. $n$이 커질수록 줄어든다: $n = 4 \to \mathrm{SE} = 10$; $n = 100 \to \mathrm{SE} = 2$; $n = 10000 \to \mathrm{SE} = 0.2$.

    (c) **하나의 표본평균** $\bar x$는 약한 큰수의 법칙(law of large numbers)에 의해 100으로 확률수렴하고, 강한 큰수의 법칙에 의해 거의 확실하게 수렴한다. 표집분포가 좁아진다는 것은 개별 $\bar x$가 100에 가까울 가능성이 점점 커진다는 뜻이다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
모표준편차가 $\sigma = 20$일 때 $n = 25, 100, 400$에 대한 표준오차를 각각 구하라. 표준오차를 지금의 절반으로 줄이려면 표본을 몇 배로 늘려야 하는가? 이 관계가 조사 설계에 어떤 뜻을 갖는가?

</div>

??? success "풀이"
    $\operatorname{SE} = \sigma/\sqrt n$이므로

    | $n$ | 25 | 100 | 400 |
    |---|---|---|---|
    | $\operatorname{SE}$ | 4.0 | 2.0 | 1.0 |

    표본을 4배로 늘릴 때마다 표준오차가 절반이 된다. 일반적으로 $\operatorname{SE}$를 $1/k$로 줄이려면 표본을 $k^2$배로 늘려야 한다.

    **조사 설계의 함의.** 정밀도의 한계수익이 빠르게 줄어든다.

    - 100명에서 400명으로 늘리면 오차한계가 절반이 된다. 비용 대비 효과가 크다.
    - 1000명에서 4000명으로 늘려도 역시 절반이 되지만, 추가 비용은 훨씬 크다.
    - 10000명에서 오차한계를 10분의 1로 줄이려면 100만 명이 필요하다. 사실상 불가능하다.

    그래서 전국 여론조사가 대개 1000명 남짓에서 멈춘다. 그 지점에서 비율의 95% 오차한계가 약 3%포인트인데($1.96\sqrt{0.5 \times 0.5/1000} = 0.031$), 그보다 더 줄이려 해도 비용이 급증할뿐더러 **표집오차가 아닌 다른 오차**(무응답, 표집틀 오차, 질문 문항의 영향)가 이미 3%를 넘기 때문이다. 표본을 키워도 이 오차들은 줄지 않는다.

    **표본 1만 명인 편향된 조사보다 표본 1000명인 제대로 된 무작위 조사가 낫다.** 1936년 《리터러리 다이제스트》가 240만 명을 조사하고도 대통령 선거 예측에 실패한 반면 갤럽이 5만 명으로 맞힌 것이 고전적인 사례다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
**표준오차와 표준편차.** 예를 들어 그 구별을 설명하라. 표본평균의 표준오차는 왜 $\sigma$가 아니라 $\sigma / \sqrt n$인가?

</div>

??? success "풀이"
    **표준편차 $\sigma$:** *모집단*(또는 하나의 표본)의 산포를 잰다. 개별 관측값이 얼마나 흩어져 있는지를 기술한다.

    **표준오차 $\sigma/\sqrt n$:** *통계량의 표집분포*(보통 표본평균)의 산포를 잰다. $\bar X$가 표본마다 얼마나 달라지는지를 기술한다.

    서로 다른 두 양이다. "[SD](../../glossary.md#sd) = 5"라고 보고하는 것은 자료를 기술하는 것이고, "[SE](../../glossary.md#se) = 0.5"라고 보고하는 것은 추정값에 대한 불확실성을 기술하는 것이다.

    **평균에서 왜 $\sigma/\sqrt n$인가?** i.i.d. 자료에 대해 $\operatorname{Var}(\bar X) = \operatorname{Var}((1/n)\sum X_i) = (1/n^2) \cdot n\sigma^2 = \sigma^2/n$임을 떠올리자. 제곱근을 취하면 SE $= \sigma/\sqrt n$이다. $\sqrt n$ 비율은 "제곱근 개선의 법칙"이다. 표본을 네 배로 늘리면 표준오차가 절반이 된다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
**비복원추출.** 평균이 $\mu$, 분산이 $\sigma^2$인 크기 $N$의 유한모집단에서 $n$개를 *비복원*으로 뽑을 때 $\bar X$의 분산을 유도하라.

</div>

??? success "풀이"
    $\operatorname{Var}(\bar X) = \frac{\sigma^2}{n} \cdot \frac{N - n}{N - 1}$이며, 뒤의 인수를 **유한모집단 수정([FPC](../../glossary.md#fpc))** 계수라 한다. 여기서 $\sigma^2 = \frac1N\sum_{j=1}^N (x_j - \mu)^2$ 은 나눗수가 $N$ 인 모분산이다.

    유도: $X_i$들은 더 이상 독립이 아니지만(두 번째 추출이 첫 번째에 의존한다) 교환 가능하고, 각 $X_i$ 의 주변분포는 모집단의 값 $N$ 개에 확률 $1/N$ 씩을 준 것이라 $\operatorname{Var}(X_i) = \sigma^2$ 이다. 합의 분산을 계산하면 이렇게 된다.

    $\operatorname{Var}(\sum X_i) = n\sigma^2 + n(n-1) \operatorname{Cov}(X_1, X_2)$이다(교환 가능하므로 공분산이 어느 쌍에서나 같다). 공분산은 $n = N$ 인 경우에서 얻는다. 모집단을 통째로 뽑으면 합이 늘 모집단 총합이라 분산이 $0$ 이므로 $N\sigma^2 + N(N-1)\operatorname{Cov}(X_1, X_2) = 0$, 곧 $\operatorname{Cov}(X_1, X_2) = -\sigma^2/(N-1)$이다.

    이것을 넣으면 $\operatorname{Var}(\sum X_i) = n\sigma^2 - n(n-1)\sigma^2/(N-1) = n\sigma^2(N-n)/(N-1)$이고, $n^2$으로 나누면 FPC 공식을 얻는다.

    **실무:** $n/N \le 0.05$이면 FPC가 1에 가까워 무시할 수 있다. $n/N$이 상당히 크면(감사, 재검표 등) FPC가 중요하며 표준오차 공식에 반드시 포함해야 한다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
중심극한정리에서의 **수렴은 각 점에서의 수렴이 아니라 분포수렴이다.** 분포수렴을 정의하고 왜 이것이 중심극한정리에 알맞은 개념인지 설명하라.

</div>

??? success "풀이"
    **분포수렴:** $X_n \xrightarrow{d} X$일 필요충분조건은 $F_X$의 모든 연속점 $x$에서 $F_{X_n}(x) \to F_X(x)$인 것이다.

    이는 확률변수 자체가 아니라 *분포*에 관한 서술이다. $X_n$과 $X$가 같은 확률공간 위에 정의될 필요도 없다. [CDF](../../glossary.md#cdf)가 수렴하기만 하면 된다.

    **왜 중심극한정리에 알맞은가:** 중심극한정리는 $\sqrt n (\bar X_n - \mu)/\sigma$의 분포를 고정된 정규분포와 비교한다. $\bar X_n$의 실현값이 어떤 특정한 정규확률변수로 수렴한다고 주장하는 것이 아니라, 오직 그 *분포*가 정규분포에 가까워진다고 말하는 것이다. 실현되는 경로마다 극한 거동이 다르지만 안정되는 것은 분포이다.

    거의 확실한 수렴과의 구별: $\bar X_n \to \mu$는 거의 확실하게 성립하지만(각 경로가 수렴한다), $\sqrt n (\bar X_n - \mu)$는 거의 확실하게 수렴하지도, 확률수렴하지도 *않는다*($\sigma > 0$ 이면 반복로그법칙에 따라 거의 모든 경로에서 상극한이 $+\infty$, 하극한이 $-\infty$ 다). 계속 요동치는 가운데 그 *분포*만 정규분포에 가까워진다. 더 강한 형태 없이 오직 분포수렴만 성립하는 것이다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
**모의실험.** 임의의 모집단에서 $\bar X$의 표집분포를 *시각화*하는 방법을 서술하라. $n = 5, 30, 100$에 대해 어떤 그림 세 개를 그리겠는가?

</div>

??? success "풀이"
    **절차:** 모집단에서 크기 $n$인 표본을 뽑아 $\bar X$를 계산한다. 이를 $B$번 반복한다(예: $B = 10000$). 그 결과 얻은 $B$개의 값이 표집분포를 근사한다.

    $n = 5, 30, 100$에 대한 **그림 세 개**를 그린다.

    1. $\bar X$의 $B$개 값에 대한 **히스토그램**에 이론적 정규분포 $N(\mu, \sigma^2/n)$을 겹쳐 그린다. 중심극한정리 근사의 품질을 눈으로 확인한다.
    2. 이론적 정규분포에 대한 **Q-Q 그림**: 중심극한정리 근사가 잘 맞으면 점들이 직선 위에 놓인다.
    3. 세 히스토그램을 나란히(또는 위아래로) 놓는 **삼중 비교**: (a) 중심이 $\mu$에 머물고, (b) 산포가 $\sigma/\sqrt n$로 줄어들며, (c) 모양이 점점 정규분포에 가까워짐을 시각적으로 확인한다.

    **이런 모의실험에서 얻는 주요 관찰은 이렇다.**

    - 대칭인 모집단(균등, 정규)에서는 $n = 5$만으로도 근사적 정규성(normality)이 충분할 수 있다.
    - 치우친 모집단(지수, 로그정규)에서는 관례적으로 $n = 30$을 기준으로 삼지만 여전히 왜도가 눈에 띌 수 있다.
    - 꼬리가 두꺼운 모집단(코시분포, 곧 $t_1$)에서는 어떤 $n$으로도 정규성이 나타나지 않는다. 중심극한정리는 유한한 분산을 요구한다.

    이런 모의실험 기반 진단이 "$n \ge 30$" 같은 경험칙을 무턱대고 적용하는 것보다 훨씬 믿을 만하다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
모집단 분포를 모르고 표본 하나만 가지고 있을 때 표집분포를 어떻게 근사하겠는가? 그 방법이 왜 통하는지 설명하라.

</div>

??? success "풀이"
    **부트스트랩**을 쓴다. 절차는 이렇다.

    1. 관측된 표본 $x_1,\dots,x_n$에서 **복원추출**로 크기 $n$인 재표본을 뽑는다.
    2. 그 재표본에서 관심 통계량 $\hat\theta^*$를 계산한다.
    3. 1~2를 $B$번(보통 1000~10000번) 반복한다.
    4. 얻은 $B$개의 $\hat\theta^*$의 분포를 $\hat\theta$의 표집분포의 근사로 쓴다.

    **왜 통하는가.** 원래 하고 싶은 일은 참 모집단 $F$에서 표본을 반복해서 뽑아 $\hat\theta$의 산포를 보는 것인데, $F$를 모르므로 할 수 없다. 부트스트랩은 $F$ 대신 **경험분포** $\hat F_n$(관측값 각각에 확률 $1/n$을 주는 분포)을 쓴다.

    $$
    \underbrace{F \to \hat\theta\text{의 분포}}_{\text{알고 싶은 것}} \quad\longleftrightarrow\quad \underbrace{\hat F_n \to \hat\theta^*\text{의 분포}}_{\text{계산할 수 있는 것}}
    $$

    글리벤코–칸텔리 정리에 따라 $\hat F_n$이 $F$로 거의 확실하게 균등수렴한다. 이것을 바탕으로, $\hat\theta = T(\hat F_n)$ 이 $F$ 의 충분히 매끄러운 범함수이면(평균처럼 2차 적률이 유한한 경우 등) 자료가 주어졌을 때 $\sqrt n(\hat\theta^* - \hat\theta)$ 의 조건부 분포가 $\sqrt n(\hat\theta - \theta)$ 의 분포를 일치적으로 근사한다. 이것이 **부트스트랩 일치성**이고 증명은 생략한다(17.1절 [부트스트랩 원리](../../ch17/bootstrap/principle.md)). 흉내 내는 것이 $\hat\theta$ 자체의 분포가 아니라 **$\hat\theta$ 와 참값의 차이**의 분포라는 점에 주의할 것. 재표집은 $\hat F_n$에서 표본을 뽑는 일을 컴퓨터로 실행한 것일 뿐이다.

    **장점.** 통계량의 표집분포를 해석적으로 구할 필요가 없다. 중앙값, 사분위범위(interquartile range), 상관계수, 두 추정값의 비처럼 공식이 어렵거나 없는 경우에도 그대로 쓸 수 있다.

    **한계.** $\hat F_n$이 $F$를 잘 대신해야 하므로 $n$이 너무 작으면 믿기 어렵다. 또 최댓값처럼 분포의 경계에 의존하는 통계량, 꼬리가 아주 두꺼워 적률이 없는 경우, 관측이 독립이 아닌 경우(시계열·군집자료)에는 그대로 쓰면 안 된다. 시계열에는 블록 부트스트랩처럼 구조를 반영한 변형이 필요하다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
$\text{Exp}(\lambda)$ 모집단의 왜도는 2이다. 표본평균의 왜도가 $2/\sqrt n$임을 보이고, "$n \ge 30$이면 정규근사가 통한다"는 규칙을 평가하라.

</div>

??? success "풀이"
    $X_i$가 독립이고 같은 분포를 따르며 3차 중심적률이 $\mu_3$, 분산이 $\sigma^2$일 때, 합의 3차 중심적률은 $n\mu_3$이고 분산은 $n\sigma^2$이므로

    $$
    \text{왜도}(\bar X) = \frac{n\mu_3}{(n\sigma^2)^{3/2}} = \frac{1}{\sqrt n}\cdot\frac{\mu_3}{\sigma^3} = \frac{\text{왜도}(X)}{\sqrt n}
    $$

    이다. 지수분포(exponential distribution)는 왜도가 2이므로 $\bar X$의 왜도가 $2/\sqrt n$이다. $\square$

    | $n$ | 5 | 30 | 100 | 400 |
    |---|---|---|---|---|
    | 왜도 | 0.894 | 0.365 | 0.200 | 0.100 |

    **규칙의 평가.** $n=30$에서 왜도가 여전히 0.37이다. 이는 무시할 만한 값이 아니다. 정규분포는 왜도가 0이고, 보통 $|{\text{왜도}}| < 0.5$면 "대략 대칭"으로 보지만 그것은 서술적 기준이지 추론의 정확성을 보장하는 기준이 아니다.

    실제로 문제가 되는 곳은 **꼬리**다. 지수 모집단에서 $n=30$일 때 명목 95% $t$ 신뢰구간의 실제 포함확률은 93% 안팎으로 떨어지고, 단측 검정의 오류율은 한쪽으로 치우친다. 중앙 부근의 확률은 잘 맞아도 꼬리에서 어긋나는 것이 중심극한정리 근사의 전형적인 실패 방식이다.

    **더 나은 규칙.** 필요한 $n$은 모집단의 왜도에 달려 있다. 위 식에서 $\bar X$의 왜도를 0.1 아래로 두려면

    $$
    n \ge \left(\frac{\text{왜도}(X)}{0.1}\right)^2
    $$

    이 필요하다. 지수분포(왜도 2)면 $n \ge 400$, 왜도가 5인 분포면 $n \ge 2500$이다. 왜도가 1 이하인 완만한 분포라면 $n=100$이면 되고, $n=30$에서도 왜도가 $1/\sqrt{30} \approx 0.18$ 이하로 내려간다.

    한마디로 **"$n \ge 30$"은 모집단이 얼마나 치우쳤는지를 전혀 보지 않는 규칙이라 믿을 수 없다.** 표본의 왜도를 실제로 재 보거나, 모의실험으로 포함확률을 확인하거나, 부트스트랩처럼 정규성을 덜 요구하는 방법을 쓰는 편이 낫다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
어느 도시의 가구 연소득은 평균 $5{,}000$ 만원, 표준편차 $3{,}000$ 만원이고 오른쪽으로 길게 치우쳐 있다. 여기서 $n = 100$ 가구를 임의로 뽑는 일을 반복한다. 이 절이 가른 세 분포를 수로 확인한다 — ① **모집단분포**(도시의 모든 가구 소득), ② **표본분포**(뽑은 $100$ 가구의 소득), ③ **표집분포**($\bar X$ 가 표본마다 달라지며 이루는 분포).

**(a)** ①②③의 중심과 표준편차를 각각 구하라(②는 근삿값으로 답해도 좋다).
**(b)** 표본크기를 $n = 400$ 으로 키우면 셋의 표준편차가 각각 어떻게 되는가? **변하지 않는 것과 변하는 것**을 가려 답하라.
**(c)** 셋 가운데 정규분포에 가까운 것은 어느 것인가? 나머지 둘은 왜 치우친 채로 남는지 설명하라.
**(d)** 「자료를 더 모으면 산포가 줄어든다」는 말은 절반만 맞다. 무엇이 줄고 무엇이 줄지 않는지를 ①②③의 이름을 써서 밝혀라.

</div>

??? success "풀이"
    **(a)** 단위는 만원이다.

    | 분포 | 중심 | 표준편차 | 모양 |
    |:---|:---|:---|:---|
    | ① 모집단분포 | $5{,}000$ | $3{,}000$ | 오른쪽으로 치우침 |
    | ② 표본분포 | $\approx 5{,}000$ | $\approx 3{,}000$ | 오른쪽으로 치우침 |
    | ③ 표집분포 | $5{,}000$ | $3{,}000/\sqrt{100} = 300$ | 거의 정규 |

    **②가 ①을 닮는다는 것이 요점이다.** 표본은 모집단에서 뽑은 것이므로 그 히스토그램은
    ①을 추정한 그림이다. $n$ 이 커지면 **더 정확히 닮아갈 뿐** $3{,}000$ 근처를
    벗어나지 않는다.

    **(b)** $n$ 에 반응하는 것은 ③뿐이고, 그것도 $\sqrt n$ 에 반비례한다.

    | 분포 | $n = 100$ | $n = 400$ | 판정 |
    |:---|:---|:---|:---|
    | ① 모집단분포 | $3{,}000$ | $3{,}000$ | 불변 (표본과 무관) |
    | ② 표본분포 | $\approx 3{,}000$ | $\approx 3{,}000$ | 거의 불변 (더 정확히 닮을 뿐) |
    | ③ 표집분포 | $300$ | $150$ | 절반으로 |

    $n$ 을 **네 배**로 해야 절반이 된다.

    **(c) ③ 표집분포만 정규에 가깝다.** 중심극한정리는 **표본평균에 작용하는** 정리이기
    때문이다. ①은 도시가 가진 사실이라 표본을 아무리 뽑아도 달라지지 않고, ②는 그 ①에서
    뽑은 것이므로 ①의 모양을 물려받아 역시 치우쳐 있다. **표본을 키우면 ②는 정규가 되는
    것이 아니라 ①을 더 닮아간다** — 「표본을 키우면 정규가 된다」는 흔한 오해가 여기서
    갈린다.

    **(d)** 줄어드는 것은 ③ 표집분포의 폭(표준오차 $300 \to 150$)이고, 줄지 않는 것은
    ① 모집단분포와 ② 표본분포의 폭(표준편차 $\approx 3{,}000$)이다.

    곧 자료를 더 모아 정밀해지는 것은 **평균이라는 추정값의 변동**이지 소득 자체의
    불평등이 아니다. $400$ 가구를 조사해도 가난한 집과 부유한 집의 격차는 그대로이며,
    다만 「평균 소득」이라는 수치를 더 좁은 오차로 말할 수 있게 될 뿐이다. 5.4절
    [표준오차](../applications/standard_error.md)가 가르는 **표준편차와 표준오차**의
    차이가 이 한 문항에 들어 있다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
**점근분포와 정확한 분포.** $\mathrm{Uniform}(0, 1)$에서 크기 $n = 5$인 표본을 뽑을 때 $\bar X$의 정확한 분포는 알려져 있다(척도조정된 어윈–홀 분포). 그 모양을 그려 보고 중심극한정리가 예측하는 정규근사와 비교하라.

</div>

??? success "풀이"
    **정확한 분포:** i.i.d. Uniform(0, 1) 다섯 개의 합은 $[0, 5]$ 위의 어윈–홀(Irwin–Hall) 분포이다. 4차 조각별 다항식이고 종 모양이며 2.5를 중심으로 대칭이다. $1/5$로 척도조정하면 $[0, 1]$ 위의 $\bar X$가 되고 $1/2$에서 정점을 이룬다.

    **중심극한정리 근사:** $\bar X \approx N(1/2, 1/(12 \cdot 5)) = N(0.5, 0.0167)$이고 표준편차는 $\approx 0.129$이다.

    **비교:** 정확한 분포는 $[0, 1]$에서 유계이지만 정규분포는 $\pm \infty$까지 뻗는다. 중앙에서는 둘이 거의 같고, 꼬리에서는 정확한 분포가 $[0, 1]$ 밖에서 확률 0인 반면 정규분포는 그곳에 작은 양의 확률을 준다. $0$ 과 $1$ 은 평균에서 $0.5/0.129 = 3.87$ 표준편차 떨어져 있으므로 양쪽에 각각 약 $5\times10^{-5}$, 합쳐 $10^{-4}$ 남짓이다.

    $n = 5$에서 이미 근사가 꽤 좋다. 균등분포의 대칭성과 유계 지지집합 덕분에 중심극한정리 수렴이 매우 빠르다. 반면 Exponential(1)에서 크기 5인 표본이라면 $\bar X$의 분포가 눈에 띄게 치우쳐 정규분포와 거리가 멀 것이다.

---

<div class="drillbox" markdown>

**연습문제 11.** <span class="diff hard" title="어려움"></span>
$\bar X$의 **정확한** 분포가 알려진 모집단을 세 가지 들고 각각의 분포를 적어라. 코시분포에서는 무슨 일이 일어나는가?

</div>

??? success "풀이"
    합에 대해 닫혀 있는(재생성을 갖는, 곧 같은 족의 독립인 확률변수를 더해도 그 족에 남는) 분포족이면 표본평균의 정확한 분포를 알 수 있다.

    **(1) 정규.** $X_i \sim N(\mu,\sigma^2)$이면

    $$
    \bar X \sim N\!\left(\mu, \frac{\sigma^2}{n}\right)
    $$

    이다. 근사가 아니라 모든 $n$에서 정확하다. $t$ 검정이 작은 표본에서도 정확한 것이 이 덕분이다(여기에 정규모집단에서 $\bar X$ 와 $S^2$ 이 독립이고 $(n-1)S^2/\sigma^2 \sim \chi^2_{n-1}$ 이라는 사실이 더해진다).

    **(2) 감마(지수 포함).** 형상 $k$, 비율 $\lambda$ 로 $X_i \sim \text{Gamma}(k,\lambda)$이면 $\sum X_i \sim \text{Gamma}(nk,\lambda)$이고, $n$ 으로 나누면 비율이 $n$ 배가 되므로

    $$
    \bar X \sim \text{Gamma}(nk,\ n\lambda)
    $$

    이다. 지수분포는 $k=1$인 경우다.

    **(3) 포아송.** $X_i \sim \text{Poisson}(\lambda)$이면 $\sum X_i \sim \text{Poisson}(n\lambda)$이므로 $\bar X$는 그 값을 $n$으로 나눈 것이다(격자 $0, 1/n, 2/n, \dots$ 위의 이산분포).

    그 밖에 이항, 음이항, 카이제곱, 균등(어윈–홀)도 정확한 분포가 알려져 있다.

    **코시분포.** $X_i \sim \text{Cauchy}(0,1)$이면

    $$
    \bar X \sim \text{Cauchy}(0,1)
    $$

    이다. **$n$과 전혀 무관하게 같은 분포다.** 표본을 100만 개 모아도 표본평균의 분포가 관측값 하나의 분포와 똑같다. 정밀도가 조금도 좋아지지 않는다.

    특성함수(characteristic function) $\varphi(t) = E[e^{itX}]$ 로 보면 명확하다. 특성함수는 적률이 없는 분포에도 늘 있고, 독립인 확률변수의 합에서는 곱이 된다. 코시분포의 특성함수는 $\varphi(t) = e^{-|t|}$이고

    $$
    \varphi_{\bar X}(t) = \left\{\varphi(t/n)\right\}^n = \left(e^{-|t|/n}\right)^n = e^{-|t|}
    $$

    으로 $n$이 지워진다.

    원인은 코시분포에 **평균이 없다**는 것이다. $E|X| = \infty$이므로 큰수의 법칙도 중심극한정리도 적용되지 않는다. 표본을 늘려도 더 극단적인 값이 그만큼 자주 나타나 평균을 계속 흔든다.

    실무적 교훈은 이렇다. **중심극한정리는 공짜가 아니다.** 유한한 분산이라는 조건이 필요하고, 그 조건이 깨지면 "표본을 늘리면 나아진다"는 직관 자체가 성립하지 않는다. 꼬리가 두꺼운 자료에서는 평균 대신 중앙값이나 절사평균처럼 로버스트한 통계량을 써야 하며, 코시분포에서도 표본중앙값은 $n$과 함께 제대로 수렴한다.

---

## 정리하며

**평균들은 어떤 모양으로 흩어지는가? 모집단의 모양을 닮는가?** 닮지 않는다. 평평한 모집단이든, 한쪽으로 치우친 모집단이든, 값이 둘뿐인 모집단이든, 표본이 커지면 평균들은 모두 종 모양으로 모인다. 모집단에서 남는 것은 중심 $\mu$ 와 폭 $\sigma/\sqrt n$ 뿐이다.

이 절에서 가져갈 것 하나만 고르라면 세 분포의 구별이다. 모집단분포는 개별 관측이 흩어진 모양이고, 표본분포는 실제로 손에 쥔 자료이며, 표집분포는 같은 크기의 표본을 무한히 반복했을 때 $\hat\theta$가 흩어지는 모양이다. 앞의 둘은 값 하나가 점 하나이지만 셋째는 표본 하나가 점 하나라는 점에서 층이 다르고, 셋 가운데 실제로 관측되는 것은 둘째뿐이다. 이 셋을 섞어 쓰는 순간 뒤의 모든 이야기가 흐려진다.

세 모의실험이 보여 준 것은 모집단의 분산이 유한하기만 하면 출발점이 무엇이든 $\bar X$의 표집분포가 종 모양으로 다가간다는 사실이다(분산이 없는 코시분포에서는 그렇지 않다는 것을 연습문제 11 이 보였다). 평평한 균등분포에서 출발하든, 오른쪽으로 길게 늘어진 지수분포에서 출발하든, 값이 둘뿐인 베르누이에서 출발하든 모집단의 모양은 씻겨 나가고 중심과 폭만 남는다(베르누이에서 본 이산성처럼 값이 놓일 자리만은 끝까지 남는다). 중심은 $\mu$에 머물고 폭은 $\sigma/\sqrt n$으로 줄어드는데, 앞의 것이 불편성이고 뒤의 것이 정밀도다. 공 세 개에서 복원으로 두 번 뽑는 마지막 예처럼 모집단이 작을 때는 가능한 표본을 모두 나열해 이 분포를 근사가 아니라 그대로 얻을 수도 있다.

끝으로 "반복추출"이 사고실험이라는 점을 잊지 말아야 한다. 현실에서 표본은 하나뿐이고 아무도 1만 번 뽑지 않는다. 그 하나가 어느 정도까지 달라질 수 있었는지를 말해 주는 것이 표집분포이며, 신뢰구간과 $p$ 값의 의미가 모두 이 가상의 반복 위에 서 있다.

다음 절 **[금융위기와 중심극한정리의 실패](financial_crisis_clt.md)**는 이 그림이 언제 무너지는지를 본다. 관측들이 서로 독립이 아니면 표집분포가 정규로 가지 않는다.
