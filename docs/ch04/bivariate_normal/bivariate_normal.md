# 이변량 정규분포

## 개요

키와 몸무게처럼 함께 움직이는 두 수를 산점도로 그리면 점들이 기울어진 타원 모양으로 모인다. 키의 평균과 분산도 알고, 몸무게의 평균과 분산도 안다고 하자.

**두 변수를 따로따로 아는 것만으로 이 타원을 그릴 수 있는가? 타원의 기울기와 넓이를 정하는 것은 무엇인가?**

**이변량 정규분포**는 일변량 정규분포를 2차원으로 확장한 것이다. 평균벡터가 중심을 옮기고 **공분산행렬이 모양을 모두 정한다.** 이 쪽에서는 공분산행렬을 네 가지로 바꾸어 가며 밀도 곡면과 등고선이 어떻게 달라지는지 보고, 그 변화를 고윳값과 행렬식으로 읽는 법을 익힌다.

---

## 1. 이변량 정규분포

<div class="defn" markdown>

### 정의 1. 이변량 정규분포 { .dfn }

확률벡터 $\mathbf{X} = (X_1, X_2)^\top$ 의 밀도가 양의 정부호(positive definite) 행렬 $\boldsymbol\Sigma$ 와 벡터 $\boldsymbol\mu$ 에 대해

$$
f(\mathbf{x}) = \frac{1}{2\pi|\boldsymbol{\Sigma}|^{1/2}} \exp\!\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})\right)
$$

이면 $\mathbf{X}$ 는 평균 $\boldsymbol\mu$, 공분산행렬 $\boldsymbol\Sigma$ 인 **이변량 정규분포**(bivariate normal distribution)를 따른다고 하고 $\mathbf{X} \sim N_2(\boldsymbol\mu, \boldsymbol\Sigma)$ 로 적는다. 두 표준편차 $\sigma_1, \sigma_2 > 0$ 과 상관계수 $\rho$ 로 적으면

$$
\boldsymbol\Sigma = \begin{pmatrix} \sigma_1^2 & \rho\sigma_1\sigma_2 \\ \rho\sigma_1\sigma_2 & \sigma_2^2\end{pmatrix}, \qquad |\boldsymbol\Sigma| = \sigma_1^2\sigma_2^2(1 - \rho^2)
$$

이고, $\boldsymbol\Sigma$ 가 양의 정부호라는 조건은 $|\rho| < 1$ 과 같다.

</div>

지수에 들어 있는 $(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$ 를 **마할라노비스 거리**(Mahalanobis distance)**의 제곱**이라 한다. 일변량의 $\left(\frac{x-\mu}{\sigma}\right)^2$ 를 2차원으로 옮긴 것이고, 나누는 일을 역행렬이 맡는다.

<div class="thmbox" markdown>

### 정리 1. 이변량 정규에서는 무상관이 곧 독립 { .thm }

$\mathbf{X} \sim N_2(\boldsymbol\mu, \boldsymbol\Sigma)$ 이면

$$
\rho = 0 \quad \Longleftrightarrow \quad X_1 \text{ 과 } X_2 \text{ 가 독립}
$$

이다.

</div>

??? proof "증명"

    독립이면 공분산이 0 이고 따라서 $\rho = 0$ 이라는 방향은 어떤 분포에서나 성립한다. 보일 것은 그 역이다.

    $\rho = 0$ 이면 $\boldsymbol\Sigma = \operatorname{diag}(\sigma_1^2, \sigma_2^2)$ 가 대각이므로 역행렬도 대각이고 $|\boldsymbol\Sigma| = \sigma_1^2\sigma_2^2$ 다. 지수의 이차형식이 **교차항 없이** 두 항으로 갈라진다.

    $$
    (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)
    = \frac{(x_1-\mu_1)^2}{\sigma_1^2} + \frac{(x_2-\mu_2)^2}{\sigma_2^2}
    $$

    지수의 합은 곱이 되므로 밀도가 두 일변량 정규밀도의 곱으로 쪼개진다.

    $$
    f(\mathbf{x}) = \underbrace{\frac{1}{\sqrt{2\pi}\sigma_1}e^{-\frac{(x_1-\mu_1)^2}{2\sigma_1^2}}}_{f_1(x_1)}
    \cdot \underbrace{\frac{1}{\sqrt{2\pi}\sigma_2}e^{-\frac{(x_2-\mu_2)^2}{2\sigma_2^2}}}_{f_2(x_2)}
    $$

    결합밀도가 각 변수만의 함수들의 곱이면 두 변수는 독립이다. $\square$

!!! warning "결합정규가 아니면 이 정리는 거짓이다"
    "무상관이면 독립"은 **이변량 정규라는 가정 위에서만** 참이다. 각각이 정규이기만 해서는 안 된다. $Z \sim N(0,1)$ 과 독립이고 $\pm1$ 을 확률 $1/2$ 씩 취하는 부호 $S$ 로 $Y = SZ$ 를 만들면 $Z$ 와 $Y$ 는 각각 표준정규이고 $\operatorname{Cov}(Z, Y) = 0$ 인데도 $|Y| = |Z|$ 라 전혀 독립이 아니다(연습문제 9). 이때 $(Z, Y)$ 의 결합분포(joint distribution)는 이변량 정규가 아니다.

---

## 2. 공분산 구조의 효과

들머리의 물음을 그림으로 확인한다. 네 가지 설정을 3차원 곡면과 등고선 그림으로 시각화한다.

| 설정 | $\boldsymbol{\Sigma}$ | 상관계수 $\rho$ |
|---|---|---|
| 독립 | $\begin{pmatrix}4&0\\0&4\end{pmatrix}$ | 0 |
| 양의 상관 | $\begin{pmatrix}4&2.8\\2.8&4\end{pmatrix}$ | 0.7 |
| 음의 상관 | $\begin{pmatrix}4&-2.8\\-2.8&4\end{pmatrix}$ | $-0.7$ |
| 분산이 다름 | $\begin{pmatrix}7&0\\0&15\end{pmatrix}$ | 0 |

<div class="exbox" markdown>

**보기 1.** <span class="diff easy" title="쉬움"></span> 공분산행렬에 따른 이변량 정규분포. 위 표의 네 $\boldsymbol\Sigma$에 대해 3차원 곡면과 등고선을 나란히 그린다.

**(1)** 네 설정의 등고선 타원의 **축 방향**과 95% 타원의 **반길이**를 고윳값으로 구하고, 곡면의 **봉우리 높이**와 타원의 **넓이**를 $\det\boldsymbol\Sigma$의 식으로 적으시오. 두 양의 곱은 무엇인가.

**(2)** (1)을 재어 확인하고, 네 설정 가운데 어느 둘이 같은 곡면의 거울상인지, 또 $\rho = 0$인 두 설정이 왜 전혀 다르게 보이는지 수로 적으시오.

</div>

??? success "풀이"

    **(1) 해석적으로.** 등고선은 $\mathbf{x}^\top\boldsymbol\Sigma^{-1}\mathbf{x} = c$를 만족하는 타원이다($\boldsymbol\mu = \mathbf 0$). $\boldsymbol\Sigma = V\Lambda V^\top$로 대각화하고 $\mathbf y = V^\top\mathbf x$로 좌표를 돌리면

    $$
    \frac{y_1^2}{\lambda_1} + \frac{y_2^2}{\lambda_2} = c
    $$

    가 되므로 **축 방향은 고유벡터**이고 **반길이는 $\sqrt{\lambda_i c}$**다. 95% 타원이면 연습문제 5가 보이는 대로 $c = \chi^2_{0.95,\,2} = 5.9915$다.

    네 $\boldsymbol\Sigma$의 고윳값을 구한다. 대각행렬인 1번과 4번은 고윳값이 대각성분 그 자체이고 고유벡터가 좌표축이다. 2번과 3번은 $\begin{pmatrix}4&\pm2.8\\\pm2.8&4\end{pmatrix}$ 꼴이라 특성방정식 $(4-\lambda)^2 = 2.8^2$에서 $\lambda = 4 \pm 2.8$, 곧 $6.8$과 $1.2$다(연습문제 3).

    | 설정 | $\lambda_1, \lambda_2$ | 장축 방향 | 95% 반길이 |
    |---|---|---|---|
    | 독립 | $4,\ 4$ | **정해지지 않는다** | $4.895,\ 4.895$ |
    | 양의 상관 | $6.8,\ 1.2$ | $(1,1)/\sqrt2$ | $6.383,\ 2.681$ |
    | 음의 상관 | $6.8,\ 1.2$ | $(1,-1)/\sqrt2$ | $6.383,\ 2.681$ |
    | 분산이 다름 | $15,\ 7$ | $(0,1)$ | $9.480,\ 6.476$ |

    첫 줄의 "정해지지 않는다"는 결함이 아니다. $\boldsymbol\Sigma = 4I$는 고윳값이 겹쳐 있어 **모든 방향이 고유벡터**다. 등고선이 원이니 장축이 따로 없는 것이 당연하고, 수치 고유분해가 어떤 축을 돌려주든 그것은 알고리즘이 고른 것이지 분포가 고른 것이 아니다.

    **봉우리 높이와 넓이.** 밀도의 최대는 $\mathbf x = \boldsymbol\mu$에서 지수가 $0$이 될 때이므로 앞의 상수가 그대로 남는다.

    $$
    f(\boldsymbol\mu) = \frac{1}{2\pi\lvert\boldsymbol\Sigma\rvert^{1/2}} = \frac{1}{2\pi\sqrt{\det\boldsymbol\Sigma}}
    $$

    타원의 넓이는 반길이의 곱에 $\pi$를 곱한 것이다.

    $$
    \text{넓이} = \pi\sqrt{\lambda_1 c}\sqrt{\lambda_2 c} = \pi c \sqrt{\lambda_1\lambda_2} = \pi c \sqrt{\det\boldsymbol\Sigma}
    $$

    $\det\boldsymbol\Sigma = \lambda_1\lambda_2$를 썼다. 뒤집어 읽으면 **$\det\boldsymbol\Sigma$가 넓이의 제곱에 비례한다.** 행렬식을 "일반화분산(generalized variance)"이라 부르는 까닭이고, 2차원에서 그것이 뜻하는 바가 곧 넓이다.

    두 양을 곱하면 $\sqrt{\det\boldsymbol\Sigma}$가 깨끗이 지워진다.

    $$
    f(\boldsymbol\mu) \times \text{넓이}
    = \frac{1}{2\pi\sqrt{\det\boldsymbol\Sigma}} \cdot \pi c \sqrt{\det\boldsymbol\Sigma}
    = \frac{c}{2} = 2.9957
    $$

    **$\boldsymbol\Sigma$에 전혀 의존하지 않는다.** 곡면 아래의 부피가 $1$이라는 제약이 있으니, 넓게 퍼지면 반드시 낮아지고 좁게 모이면 반드시 높아진다. 포아송 쪽에서 봉우리가 $\lambda^{-1/2}$로 낮아진 것과 같은 보존이 2차원에서 이렇게 나타난다.

    **(2) 수치적으로.** 먼저 쪽의 그림을 그린다.

    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import multivariate_normal

    plt.rcParams["font.sans-serif"] = ["NanumGothic", "Apple SD Gothic Neo", "Malgun Gothic"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    # 공분산행렬 [[var_X, cov], [cov, var_Y]] 를 네 가지로 바꿔 가며 본다.
    # 분산이 4일 때 rho = cov/4 이므로 cov = 2.8 이면 rho = 0.7 이다.
    #   1) 비대각이 0     -> 독립. 등고선이 원이 된다.
    #   2) 비대각이 양수  -> 등고선이 우상향 타원으로 기운다.
    #   3) 비대각이 음수  -> 좌상향으로 기운다.
    #   4) 대각이 서로 다름 -> 기울지는 않지만 세로로 늘어난 타원이 된다.
    # 4번이 중요하다. **타원이 늘어난 것과 기운 것은 다른 이야기다.**
    configs = [
        {"label": "Independent (ρ=0)", "mu": [0, 0], "cov": [[4, 0], [0, 4]]},
        {"label": "Positive corr (ρ=0.7)", "mu": [0, 0], "cov": [[4, 2.8], [2.8, 4]]},
        {"label": "Negative corr (ρ=−0.7)", "mu": [0, 0], "cov": [[4, -2.8], [-2.8, 4]]},
        {"label": "Unequal variances", "mu": [0, 0], "cov": [[7, 0], [0, 15]]},
    ]

    x = np.linspace(-10, 10, 200)
    # meshgrid: 1차원 격자 두 개를 2차원 좌표판으로 펼친다.
    # X[i,j], Y[i,j] 가 (i,j) 칸의 좌표가 된다.
    X, Y = np.meshgrid(x, x)

    fig = plt.figure(figsize=(18, 12))
    for i, cfg in enumerate(configs):
        # dstack으로 (X, Y)를 마지막 축에 쌓아 (200, 200, 2) 모양을 만든다.
        # scipy의 다변량 pdf는 "마지막 축이 좌표"인 배열을 받는다.
        pos = np.dstack((X, Y))
        rv = multivariate_normal(mean=cfg["mu"], cov=cfg["cov"])
        Z = rv.pdf(pos)      # 각 격자점에서의 밀도. (200, 200) 모양

        # 3차원 곡면
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.85, edgecolor="none")
        ax.set_title(cfg["label"], fontsize=9)

        # 등고선
        ax2 = fig.add_subplot(2, 4, i + 5)
        ax2.contourf(X, Y, Z, levels=20, cmap="viridis")
        ax2.contour(X, Y, Z, levels=8, colors="white", linewidths=0.5)
        ax2.set_title(cfg["label"], fontsize=9)
        ax2.set_aspect("equal")

    plt.suptitle("Bivariate Normal: 3D Surface (top) and Contour (bottom)")
    plt.tight_layout()
    plt.show()
    ```

    ![Bivariate Normal: 3D Surface (top) and Contour (bottom)](./img/bivariate_normal_30.png)

    위줄의 곡면은 세로축의 척도가 칸마다 다르므로 봉우리 높이는 세로축의 수로 읽어야 한다. 넷째가 약 $0.0155$ 로 가장 낮고 넓게 퍼졌고, 첫째가 약 $0.040$, 둘째와 셋째가 약 $0.056$ 으로 가장 높고 뾰족하다. 아래줄의 등고선은 첫째가 원, 둘째가 우상향 타원, 셋째가 좌상향 타원, 넷째가 세로로 늘어난 타원이다. 수로 재 본다.

    ```python
    import numpy as np
    from math import pi, sqrt
    from scipy import stats

    c = stats.chi2(2).ppf(0.95)          # 95% 타원의 임계값
    print(f"chi2_2 의 95% 분위수 c = {c:.4f}")
    print(f"{'설정':>12}{'고윳값':>18}{'det':>9}{'sqrt(det)':>11}{'tr':>6}"
          f"{'반길이':>17}{'봉우리':>10}{'95% 넓이':>11}{'봉우리x넓이':>13}")

    configs = [("독립 (rho=0)", [[4, 0], [0, 4]]),
               ("양의 상관", [[4, 2.8], [2.8, 4]]),
               ("음의 상관", [[4, -2.8], [-2.8, 4]]),
               ("분산이 다름", [[7, 0], [0, 15]])]

    rng = np.random.default_rng(0)
    for label, S in configs:
        S = np.array(S, float)
        lam, V = np.linalg.eigh(S)
        lam = lam[::-1]                   # 큰 것부터
        det = np.linalg.det(S)
        semi = np.sqrt(lam * c)
        peak = 1 / (2 * pi * sqrt(det))
        area = pi * c * sqrt(det)
        print(f"{label:>12}{str(np.round(lam, 2)):>18}{det:>9.2f}{sqrt(det):>11.4f}"
              f"{np.trace(S):>6.1f}{str(np.round(semi, 3)):>17}{peak:>10.5f}{area:>11.2f}"
              f"{peak*area:>13.4f}")

    print(f"\n봉우리 x 넓이 = c/2 = {c/2:.4f} 이어야 한다")

    # 95% 타원이 정말 95% 를 담는가. 마할라노비스 거리로 센다.
    for label, S in configs:
        S = np.array(S, float)
        X = rng.multivariate_normal([0, 0], S, size=400_000)
        d2 = np.einsum("ij,jk,ik->i", X, np.linalg.inv(S), X)
        hit = np.mean(d2 <= c)
        print(f"{label:>12}: 95% 타원 안의 비율 {hit:.4f}   SE {sqrt(0.95*0.05/400_000):.4f}"
              f"   z = {(hit-0.95)/sqrt(0.95*0.05/400_000):+.2f}")
    ```

    출력:

    ```
    chi2_2 의 95% 분위수 c = 5.9915
              설정               고윳값      det  sqrt(det)    tr              반길이       봉우리     95% 넓이       봉우리x넓이
      독립 (rho=0)           [4. 4.]    16.00     4.0000   8.0    [4.895 4.895]   0.03979      75.29       2.9957
           양의 상관         [6.8 1.2]     8.16     2.8566   8.0    [6.383 2.681]   0.05572      53.77       2.9957
           음의 상관         [6.8 1.2]     8.16     2.8566   8.0    [6.383 2.681]   0.05572      53.77       2.9957
          분산이 다름         [15.  7.]   105.00    10.2470  22.0    [9.48  6.476]   0.01553     192.88       2.9957

    봉우리 x 넓이 = c/2 = 2.9957 이어야 한다
      독립 (rho=0): 95% 타원 안의 비율 0.9499   SE 0.0003   z = -0.21
           양의 상관: 95% 타원 안의 비율 0.9497   SE 0.0003   z = -0.88
           음의 상관: 95% 타원 안의 비율 0.9505   SE 0.0003   z = +1.49
          분산이 다름: 95% 타원 안의 비율 0.9498   SE 0.0003   z = -0.67
    ```

    (1)의 표가 그대로 나온다. 고윳값 $\{4,4\}$, $\{6.8, 1.2\}$, $\{6.8,1.2\}$, $\{15,7\}$과 반길이 $4.895$, $(6.383, 2.681)$, $(9.480, 6.476)$이 손계산과 일치한다.

    **곱이 상수다.** 마지막 열이 네 설정 모두 $2.9957$이고 $c/2 = 5.9915/2$와 같다. 봉우리 높이는 $0.0155$부터 $0.0557$까지 $3.6$배 차이 나고 넓이는 $53.8$부터 $192.9$까지 $3.6$배 차이 나는데, 둘의 곱은 꼼짝하지 않는다. **산포와 높이는 서로를 정확히 상쇄한다.**

    **거울상인 둘.** 양의 상관과 음의 상관이 고윳값·행렬식·반길이·봉우리·넓이를 **모두 똑같이** 갖는다. 다른 것은 고유벡터의 방향뿐이다. 실제로 $(x_1, x_2) \mapsto (x_1, -x_2)$는 $\rho$의 부호만 바꾸고 $\det\boldsymbol\Sigma$는 그대로 두는 변환이므로, 두 곡면은 한 곡면을 뒤집어 놓은 것이다. 3차원 그림만 보고 둘을 구별할 수 없고 등고선의 기울기를 보아야 한다.

    **$\rho = 0$인 둘이 왜 다른가.** 첫째와 넷째가 모두 $\rho = 0$인데 넓이가 $75.29$와 $192.88$로 $2.6$배 차이 난다. $\rho$는 **기울기**만 말하고 **크기**는 말하지 않기 때문이다. 넷째는 기울지 않았을 뿐이고 세로로 $9.48$, 가로로 $6.48$까지 늘어나 있다. 코드 주석의 "타원이 늘어난 것과 기운 것은 다른 이야기다"가 이 두 줄의 대비다.

    **대각합과 행렬식이 다른 것을 센다.** 첫째·둘째·셋째의 대각합이 모두 $8.0$으로 같다. 곧 $\operatorname{Var}(X_1) + \operatorname{Var}(X_2)$가 같다는 뜻이다. 그런데 넓이는 $75.29$ 대 $53.77$로 다르다. 상관이 붙으면 총분산은 그대로인데 **타원이 좁아진다.** 분산이 한 방향으로 몰리기 때문이다($6.8$과 $1.2$로 쪼개진다). 대각합은 고윳값의 합, 행렬식은 고윳값의 곱이라 같은 합을 어떻게 쪼개는지에 따라 곱이 달라지고, $\lambda_1 = \lambda_2$일 때 곱이 최대가 된다. **원이 같은 총분산에서 가장 넓은 타원이다.**

    **95% 타원은 정말 95%를 담는다.** 네 설정에서 모의로 잰 포함률이 $0.9497 \sim 0.9505$이고 $z$가 $-0.88$에서 $+1.49$ 사이다. $c = \chi^2_{0.95,\,2}$라는 선택이 $\boldsymbol\Sigma$에 상관없이 작동한다는 것이 확인된다. 연습문제 5가 보이는 대로 마할라노비스 거리의 제곱이 $\boldsymbol\Sigma$와 무관하게 $\chi^2_2$를 따르기 때문이다.

---

## 3. 등고선 타원 읽기

- **$\rho = 0$이고 분산이 같을 때:** 등고선이 원이다. $X_1$과 $X_2$가 독립이며 산포가 동일하다.
- **$\rho > 0$:** 타원의 장축이 우상향(기울기가 양수)으로 기운다. 양의 연관성이다. 두 분산이 같으면 장축이 정확히 $X_1 = X_2$ 대각선 방향이다.
- **$\rho < 0$:** 타원의 장축이 우하향으로 기운다. 음의 연관성이다. 두 분산이 같으면 장축이 정확히 $X_1 = -X_2$ 방향이다.
- **분산이 다를 때:** 분산이 큰 축 방향으로 타원이 길쭉해진다.

<div class="thmbox" markdown>

### 정리 2. 봉우리 높이와 타원 넓이의 곱은 공분산행렬과 무관하다 { .thm }

$\mathbf{X} \sim N_2(\boldsymbol\mu, \boldsymbol\Sigma)$ 와 $c > 0$ 에 대해 등밀도 곡선이 둘러싸는 영역

$$
E_c = \{\mathbf{x} : (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu) \le c\}
$$

는 축 방향이 $\boldsymbol\Sigma$ 의 고유벡터이고 반길이가 $\sqrt{\lambda_i c}$ 인 타원이며, 그 넓이는 $\pi c \sqrt{|\boldsymbol\Sigma|}$ 다. 밀도의 봉우리 높이가 $f(\boldsymbol\mu) = \bigl(2\pi\sqrt{|\boldsymbol\Sigma|}\bigr)^{-1}$ 이므로

$$
f(\boldsymbol\mu) \times \bigl|E_c\bigr| = \frac{c}{2}
$$

로 **$\boldsymbol\Sigma$ 에 전혀 의존하지 않는다.**

</div>

??? proof "증명"

    $\boldsymbol\Sigma$ 는 대칭이고 양의 정부호이므로 $\boldsymbol\Sigma = V\Lambda V^\top$ 로 **직교 대각화**된다. $V$ 의 열이 고유벡터, $\Lambda = \operatorname{diag}(\lambda_1, \lambda_2)$ 이고 $\lambda_i > 0$ 이다. $\mathbf{y} = V^\top(\mathbf{x}-\boldsymbol\mu)$ 로 좌표를 돌리면 $\boldsymbol\Sigma^{-1} = V\Lambda^{-1}V^\top$ 이므로 이차형식이

    $$
    (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu) = \mathbf{y}^\top\Lambda^{-1}\mathbf{y} = \frac{y_1^2}{\lambda_1} + \frac{y_2^2}{\lambda_2}
    $$

    가 된다. 곧 $E_c$ 는 돌린 좌표계에서 **좌표축에 정렬된** 타원 $\frac{y_1^2}{\lambda_1 c} + \frac{y_2^2}{\lambda_2 c} \le 1$ 이고 반길이가 $\sqrt{\lambda_i c}$ 다. 축 방향은 $\mathbf{y}$ 축을 되돌린 것, 곧 고유벡터다.

    $V$ 가 직교행렬이라 $|\det V| = 1$ 이므로 **회전은 넓이를 바꾸지 않는다.** 따라서

    $$
    |E_c| = \pi\sqrt{\lambda_1 c}\sqrt{\lambda_2 c} = \pi c\sqrt{\lambda_1\lambda_2} = \pi c\sqrt{|\boldsymbol\Sigma|}
    $$

    다. $|\boldsymbol\Sigma| = \lambda_1\lambda_2$ 를 썼다. 봉우리는 지수가 0 이 되는 $\mathbf{x} = \boldsymbol\mu$ 에서이고 그 값은 앞의 상수뿐이다. 두 양을 곱하면

    $$
    \frac{1}{2\pi\sqrt{|\boldsymbol\Sigma|}}\cdot \pi c\sqrt{|\boldsymbol\Sigma|} = \frac{c}{2}
    $$

    로 $\sqrt{|\boldsymbol\Sigma|}$ 가 깨끗이 지워진다. $\square$

    **부피 1 이라는 제약이 이 보존을 만든다.** 넓게 퍼지면 반드시 낮아지고 좁게 모이면 반드시 높아진다. 그 퍼짐을 재는 양이 $|\boldsymbol\Sigma|$ 이고 이것을 **일반화분산**이라 부른다. 2차원에서 그 제곱근이 타원의 넓이에 비례한다. 보기 1 에서 네 설정의 수를 모두 잰다.

---

<div class="storybox" markdown>

**그림으로 보는 통계학 1.** 식이 나오기 전에 손으로 그린 등고선

<figure markdown>
  ![가로축은 자식의 키, 세로축은 중간부모의 키인 격자에 사람 수가 칸마다 적혀 있고, 그 위에 타원 하나와 중심을 지나는 여러 직선이 겹쳐 그려져 있다](./img/dc__galton1886_plate10.png){ width=520 }
  <figcaption markdown>골턴 「유전되는 키에서 평범으로의 회귀」($1886$)의 도판. 표제에 「표 1 을 옮긴 그림」이라 적혀 있다. *(Wikimedia Commons, PD-Art)*</figcaption>
</figure>

정의 1 은 이변량 정규의 밀도를 지수 안의 이차형식 하나로 적었고, 그래서 등밀도 집합이
타원이 된다(정리 2). 그 타원이 **자료에서 처음 눈에 보인 자리**가 위의 그림이다. 식보다
그림이 먼저였다.

가로는 다 자란 자식의 키, 세로는 아버지와 어머니의 키를 평균한 **중간부모**의 키다. 칸마다
적힌 수는 그 조합에 해당하는 사람 수다. 표제 아래에 「모든 여자의 키에 $1.08$ 을 곱했다」는
단서까지 인쇄되어 있다. 골턴은 도수가 비슷한 칸들을 손으로 둘러보았고, 그렇게 두른 선이
**타원**으로 나왔다.

놀라운 것은 그가 타원을 가정하지 않았다는 점이다. 키 자료를 격자에 적고 비슷한 수를 이었을
뿐인데 정의 1 이 예언하는 꼴이 나왔다. 오늘 우리는 그 까닭을 안다 — 이차형식의 등위집합이라
타원일 수밖에 없다. 골턴에게는 그 식이 없었고, 그래서 친구인 수학자에게 그림을 들고 가
「이것이 무엇이냐」고 물어야 했다.

그가 그림에 직접 적어 넣은 선 셋도 정의 1 에서 그대로 나온다. 「수평 접점의 자취」와
「수직 접점의 자취」는 두 조건부평균의 자취 — 오늘의 회귀직선 둘 — 이고, 「Major axes」는
공분산행렬의 **고유벡터 방향**이다(정리 2 가 타원의 축이 고유벡터라고 말하는 그 축이다).
셋이 서로 겹치지 않는다는 것이 그림에서 바로 보이는데, 겹치지 않는 까닭을 식으로 말하면
회귀직선의 기울기가 $\rho\,\sigma_2/\sigma_1$ 이고 장축의 기울기는 그와 다르기 때문이다.
$0 < |\rho| < 1$ 인 한 둘은 어긋난다.

큰 부모의 자식이 부모만큼 크지는 않다는 이 「덜 가파름」에 골턴은 **회귀**라는 이름을
붙였다. 자식의 편차가 중간부모 편차의 $\tfrac23$ 쯤이었다. 이름만 남아 오늘날에는
되돌아감과 상관없는 직선까지 회귀직선이라 부른다.

같은 자료를 **수로** 읽은 것은 12.1절 [상관의 이해](../../ch12/linear_regression/understanding.md)의 상자에 있다.
그 상관이 $0.46$ 이고, 골턴이 이 그림을 그린 까닭과 그 계획이 자기 수에 어떻게 걸려 넘어졌는지를 거기서 따진다.

_확인한 곳 — 골턴 「Regression towards Mediocrity in Hereditary Stature」(*Journal of the Anthropological Institute* $15$, $1886$, $246$–$263$ 쪽) — [원문 스캔](https://galton.org/essays/1880-1889/galton-1886-jaigi-regression-stature.pdf). 표제의 「DIAGRAM BASED ON TABLE I.」와 「all female heights are multiplied by 1·08」, 그리고 「Locus of horizontal tangential points」·「Locus of vertical tangential points」·「Major axes」는 **위 도판에서 직접 읽었다.** 두 접점 자취의 기울기가 각각 $\tfrac23$ 과 $\tfrac13$ 이라는 것은 같은 논문 $255$ 쪽에 있다_

</div>


## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
$\boldsymbol{\Sigma} = \begin{pmatrix}4&2.8\\2.8&4\end{pmatrix}$인 이변량 정규분포의 상관계수 $\rho$를 계산하라.

</div>

??? success "풀이"
    $$
    \rho = \frac{\operatorname{Cov}(X_1, X_2)}{\sigma_1 \sigma_2} = \frac{2.8}{\sqrt{4}\sqrt{4}} = \frac{2.8}{4} = 0.7
    $$

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
이변량 정규분포에서 무상관성이 독립성(independence)을 함의함을 보여라.

</div>

??? success "풀이"
    $\rho = 0$이면 공분산행렬이 대각행렬 $\boldsymbol{\Sigma} = \operatorname{diag}(\sigma_1^2, \sigma_2^2)$이다. 그러면 이렇게 된다.

    $$
    f(x_1, x_2) = \frac{1}{2\pi\sigma_1\sigma_2}\exp\!\left(-\frac{(x_1-\mu_1)^2}{2\sigma_1^2} - \frac{(x_2-\mu_2)^2}{2\sigma_2^2}\right) = f_1(x_1)\cdot f_2(x_2)
    $$

    결합밀도가 주변밀도의 곱으로 인수분해되므로 $X_1$과 $X_2$는 독립이다. $\square$

    **일반적으로는 성립하지 않는다.** [3.4절 독립성과 무상관성의 차이](../../ch03/rv/independence_vs_zero_corr.md)에서 보았듯 무상관인 확률변수가 의존적인 예는 얼마든지 있다. 이변량 정규분포는 그 함의가 되살아나는 특수한 경우이며, 결정적인 것은 $(X_1, X_2)$가 **결합**정규라는 가정이다. 주변분포가 각각 정규인 것만으로는 부족하다는 것을 연습문제 9가 보여 준다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
$\boldsymbol{\Sigma} = \begin{pmatrix}4&2.8\\2.8&4\end{pmatrix}$의 고윳값과 고유벡터를 계산하고 등고선 타원의 방향을 서술하라.

</div>

??? success "풀이"
    특성방정식은 $(4-\lambda)^2 - 2.8^2 = 0$이다.

    $$
    \lambda^2 - 8\lambda + 16 - 7.84 = 0 \implies \lambda^2 - 8\lambda + 8.16 = 0
    $$

    $$
    \lambda = \frac{8 \pm \sqrt{64 - 32.64}}{2} = \frac{8 \pm 5.6}{2}
    $$

    따라서 $\lambda_1 = 6.8$, $\lambda_2 = 1.2$이다.

    $\lambda_1 = 6.8$에 대한 고유벡터는 $(1, 1)^\top/\sqrt{2}$이다($X_1 = X_2$ 방향).
    $\lambda_2 = 1.2$에 대한 고유벡터는 $(1, -1)^\top/\sqrt{2}$이다($X_1 = -X_2$ 방향).

    타원의 장축은 $(1,1)$ 방향이고 반길이가 $\sqrt{6.8} \approx 2.61$이며, 단축은 $(1,-1)$ 방향이고 반길이가 $\sqrt{1.2} \approx 1.10$이다. 이 반길이는 이차형식의 값이 $c = 1$인 등고선의 것이고, 다른 $c$에서는 $\sqrt{c}$배가 된다(연습문제 5).

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
이변량 정규 $(\boldsymbol{\mu}, \boldsymbol{\Sigma})$에서 $X_1$의 주변분포가 $N(\mu_1, \sigma_1^2)$임을 증명하라.

</div>

??? success "풀이"
    결합밀도에서 $X_2$를 적분해 없앤다. 지수부를 $(x_1, x_2)$의 이차형식으로 쓰고 $x_2$에 대해 완전제곱식을 만든다. $z_i = (x_i - \mu_i)/\sigma_i$ 로 두면 연습문제 10의 항등식 $z_1^2 - 2\rho z_1z_2 + z_2^2 = (1-\rho^2)z_1^2 + (z_2 - \rho z_1)^2$ 에 의해 지수가 $-\frac{z_1^2}{2} - \frac{(z_2-\rho z_1)^2}{2(1-\rho^2)}$ 로 갈라진다. 뒤 항의 $x_2$ 에 대한 적분은 가우스 적분이라 $\sqrt{2\pi}\,\sigma_2\sqrt{1-\rho^2}$ 이 되고, 이것이 앞의 상수 $\frac{1}{2\pi\sigma_1\sigma_2\sqrt{1-\rho^2}}$ 과 약분되어 다음이 남는다.

    $$
    f_{X_1}(x_1) = \frac{1}{\sigma_1\sqrt{2\pi}}\exp\!\left(-\frac{(x_1 - \mu_1)^2}{2\sigma_1^2}\right)
    $$

    다른 방법으로, $X_1 = (1, 0)\mathbf{X}$임에 주목하자. 다변량 정규분포의 임의의 선형변환은 정규분포이며 평균이 $(1,0)\boldsymbol{\mu} = \mu_1$, 분산이 $(1,0)\boldsymbol{\Sigma}(1,0)^\top = \sigma_1^2$이다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
$(\mathbf{X}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{X}-\boldsymbol\mu) \sim \chi^2_2$임을 이용해 확률 95%를 담는 등고선 타원을 구하라. 연습문제 3의 $\boldsymbol\Sigma$에 대해 장축과 단축의 반길이를 계산하라. 또 "$1\sigma$ 타원"이 담는 확률이 68%가 아닌 이유를 설명하라.

</div>

??? success "풀이"
    $\boldsymbol\Sigma^{-1/2}(\mathbf{X}-\boldsymbol\mu) = \mathbf{Z} \sim N(\mathbf{0}, I)$로 두면 이차형식이 $Z_1^2 + Z_2^2$이고, 이는 자유도 2인 카이제곱분포(chi-squared distribution)를 따른다. 따라서 95% 영역은

    $$
    (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu) \le \chi^2_{0.95,\,2} = 5.991
    $$

    이다.

    **반길이.** 고유벡터 방향으로 좌표를 잡으면 타원이 $y_1^2/\lambda_1 + y_2^2/\lambda_2 \le c$가 되므로 반길이는 $\sqrt{\lambda_i c}$이다.

    $$
    \text{장축 반길이} = \sqrt{6.8 \times 5.991} = 6.38, \qquad \text{단축 반길이} = \sqrt{1.2 \times 5.991} = 2.68
    $$

    이며 방향은 각각 $(1,1)/\sqrt2$와 $(1,-1)/\sqrt2$이다.

    **왜 68%가 아닌가.** $c = 1$인 타원이 담는 확률은

    $$
    P(\chi^2_2 \le 1) = 1 - e^{-1/2} = 0.393
    $$

    으로 39.3%에 지나지 않는다. 68%는 **일변량**의 수이며, 차원이 늘면 같은 $c$가 담는 확률이 줄어든다. 표준화한 좌표에서 $c = 1$ 타원은 원 $z_1^2 + z_2^2 \le 1$ 인데, 이 원 안에 들려면 두 좌표가 각각 $1\sigma$ 안에 드는 것보다도 더 엄격한 조건을 맞춰야 하기 때문이다.

    차원이 높아질수록 이 현상이 심해진다. $d$차원에서 $c=1$ 타원의 확률은 $P(\chi^2_d \le 1)$로, $d=10$이면 $0.0002$에 지나지 않는다. 고차원에서 질량이 중심이 아니라 껍질에 몰린다는 "차원의 저주"의 한 얼굴이다. **다변량에서는 등고선의 확률을 반드시 $\chi^2_d$로 계산해야 한다.**

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
$|\boldsymbol\Sigma| = \sigma_1^2\sigma_2^2(1-\rho^2)$임을 확인하고, $\rho \to \pm1$일 때 무슨 일이 일어나는지 설명하라. 밀도함수의 어느 부분이 문제가 되는가?

</div>

??? success "풀이"
    $\boldsymbol\Sigma = \begin{pmatrix}\sigma_1^2 & \rho\sigma_1\sigma_2 \\ \rho\sigma_1\sigma_2 & \sigma_2^2\end{pmatrix}$이므로

    $$
    |\boldsymbol\Sigma| = \sigma_1^2\sigma_2^2 - \rho^2\sigma_1^2\sigma_2^2 = \sigma_1^2\sigma_2^2(1-\rho^2)
    $$

    이다. 연습문제 3의 예에서 $4\times4 - 2.8^2 = 8.16$이고, 고윳값의 곱 $6.8 \times 1.2 = 8.16$과 같다. 행렬식이 고윳값의 곱이라는 사실의 확인이다.

    **$\rho \to \pm1$이면** $|\boldsymbol\Sigma| \to 0$이다. 밀도함수

    $$
    f(\mathbf{x}) = \frac{1}{2\pi|\boldsymbol\Sigma|^{1/2}}\exp\!\left(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right)
    $$

    에서 앞의 상수가 발산하고, $\boldsymbol\Sigma^{-1}$이 아예 존재하지 않게 된다. 기하적으로는 타원이 점점 납작해지다가 $\rho = \pm1$에서 **선분으로 찌그러진다.**

    이때 분포는 사라지는 것이 아니라 2차원 평면의 한 직선 위에 온전히 놓이는 **퇴화분포**(degenerate distribution)가 된다. $\rho = 1$이면 $X_2 - \mu_2 = (\sigma_2/\sigma_1)(X_1-\mu_1)$이 확률 1로 성립한다. 넓이가 0인 직선 위에 확률이 모두 실려 있으므로 평면 위에서 적분해 확률을 주는 밀도함수는 없지만(2차원 르베그 측도에 대한 밀도가 없다는 말이다) 분포 자체는 잘 정의되며, 이런 경우까지 다루려고 다변량 정규분포를 밀도가 아니라 **특성함수**(characteristic function) $E[e^{i\mathbf{t}^\top\mathbf{X}}]$로 정의하는 방식이 널리 쓰인다. 특성함수는 밀도가 없는 분포에서도 언제나 존재하기 때문이다.

    실무에서는 이것이 수치 문제로 나타난다. 변수들이 거의 완전상관이면($\rho \approx 0.999$) $\boldsymbol\Sigma$가 거의 특이해져 역행렬 계산이 불안정해진다. 회귀에서의 다중공선성(multicollinearity)이 정확히 같은 문제이며, 능형회귀(ridge regression)가 대각선에 작은 값을 더해 이를 완화한다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
두 자산의 수익률이 이변량 정규분포를 따르고 $\sigma_1 = 0.2$, $\sigma_2 = 0.3$, $\rho = 0.3$이다. 비중 $w$와 $1-w$로 나눈 포트폴리오의 분산을 최소로 하는 $w$를 구하고, 그때의 표준편차를 두 자산 각각과 견주어라.

</div>

??? success "풀이"
    포트폴리오 수익률은 선형결합이므로 다시 정규분포를 따르고, 그 분산은

    $$
    \sigma_p^2(w) = w^2\sigma_1^2 + (1-w)^2\sigma_2^2 + 2w(1-w)\rho\sigma_1\sigma_2
    $$

    이다. $w$로 미분해 0으로 두면

    $$
    w^* = \frac{\sigma_2^2 - \rho\sigma_1\sigma_2}{\sigma_1^2 + \sigma_2^2 - 2\rho\sigma_1\sigma_2}
    $$

    을 얻는다. $\rho\sigma_1\sigma_2 = 0.3(0.2)(0.3) = 0.018$이므로

    $$
    w^* = \frac{0.09 - 0.018}{0.04 + 0.09 - 0.036} = \frac{0.072}{0.094} = 0.766
    $$

    이다. 그때

    $$
    \sigma_p^2 = 0.03485, \qquad \sigma_p = 0.187
    $$

    이다.

    **분산투자의 이득이 여기에 있다.** 두 자산의 표준편차가 각각 0.2와 0.3인데, 섞은 결과가 **둘 중 작은 것보다도 작다**(0.187 < 0.2). 상관이 완전하지 않기 때문이며, 한쪽이 나쁠 때 다른 쪽이 부분적으로 상쇄해 주는 덕분이다.

    $\rho$가 작을수록 이득이 커진다. $\rho = 0$이면 $w^* = 0.692$, $\sigma_p = 0.166$으로 더 좋아지고, $\rho = -1$이면 분산을 0으로 만들 수도 있다. 반대로 $\rho = 1$이면 이득이 전혀 없다. 금융위기 때 자산 간 상관이 함께 1 가까이로 치솟아 분산투자가 무너지는 현상이 이 공식의 어두운 면이다.

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
$\boldsymbol\Sigma = LL^\top$(촐레스키 분해(Cholesky decomposition), $L$은 하삼각행렬)일 때 $\mathbf{Z} = L^{-1}(\mathbf{X}-\boldsymbol\mu)$가 표준 이변량 정규분포를 따름을 보이고, 이 사실의 쓸모를 두 가지 들어라.

</div>

??? success "풀이"
    $\mathbf{X}$가 정규벡터이므로 선형변환 $\mathbf{Z}$도 정규벡터다. 평균은 $L^{-1}(\boldsymbol\mu - \boldsymbol\mu) = \mathbf{0}$이고 공분산은

    $$
    \operatorname{Cov}(\mathbf{Z}) = L^{-1}\boldsymbol\Sigma (L^{-1})^\top = L^{-1}LL^\top(L^\top)^{-1} = I
    $$

    이다. 따라서 $\mathbf{Z} \sim N(\mathbf{0}, I)$이고 성분이 독립인 표준정규확률변수다. $\square$

    **쓸모 1 — 난수 생성.** 거꾸로 읽으면 $\mathbf{X} = \boldsymbol\mu + L\mathbf{Z}$이므로, 독립인 표준정규 난수 둘만 있으면 원하는 공분산의 정규벡터를 만들 수 있다. `np.linalg.cholesky(Sigma)` 한 줄이면 된다.

    **쓸모 2 — 마할라노비스 거리의 계산.** 이차형식이

    $$
    (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu) = \|L^{-1}(\mathbf{x}-\boldsymbol\mu)\|^2
    $$

    가 되므로, $\boldsymbol\Sigma$의 역행렬을 직접 구하지 않고 삼각행렬에 대한 전진대입(forward substitution, 첫 식부터 미지수를 하나씩 차례로 푸는 것)만으로 계산할 수 있다. 빠르고 수치적으로 훨씬 안정적이다. 다변량 정규 로그밀도를 계산하는 라이브러리가 모두 이 방식을 쓰며, $\ln|\boldsymbol\Sigma| = 2\sum_i \ln L_{ii}$도 공짜로 얻는다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
$X \sim N(0,1)$이고 $S$가 $X$와 독립이며 $\pm1$을 확률 $1/2$씩 취할 때 $Y = SX$를 생각하자. $Y$의 주변분포를 구하고, $(X, Y)$가 이변량 정규분포가 **아님**을 보여라.

</div>

??? success "풀이"
    **$Y$의 주변분포.** 전체확률로 조건을 나누면

    $$
    P(Y \le y) = \tfrac12 P(X \le y) + \tfrac12 P(-X \le y) = \tfrac12\Phi(y) + \tfrac12\Phi(y)= \Phi(y)
    $$

    이다($-X$도 $N(0,1)$이므로). 따라서 $Y \sim N(0,1)$이다.

    **이변량 정규가 아닌 이유.** 두 가지로 보일 수 있다.

    첫째, $|Y| = |X|$가 확률 1로 성립한다. 즉 $(X,Y)$의 질량이 전부 두 직선 $y = x$와 $y = -x$ 위에 놓인다. 이변량 정규분포는 밀도가 평면 전체에서 양수이거나(비퇴화) 한 직선(극단에서는 한 점) 위에 놓이거나(퇴화) 둘 중 하나이지, 두 직선에 걸칠 수 없다.

    둘째, 무상관인데 독립이 아니다.

    $$
    \operatorname{Cov}(X,Y) = E[SX^2] = E[S]E[X^2] = 0 \times 1 = 0
    $$

    인데, $|Y| = |X|$이므로 $X$를 알면 $Y$의 절댓값을 완전히 알 수 있어 독립이 아니다. 연습문제 2에 따라 이변량 정규였다면 무상관이 곧 독립이어야 하므로 모순이다.

    **교훈.** **주변분포가 둘 다 정규라고 해서 결합분포가 이변량 정규인 것은 아니다.** 이 함정은 실무에서도 흔하다. 각 변수의 히스토그램이나 Q-Q 그림이 정규적으로 보인다고 다변량 정규성(normality)을 결론지을 수 없으며, 산점도(scatter plot)를 보거나 마할라노비스 거리의 $\chi^2$ 적합을 확인해야 한다. 실제로 두 변수의 주변분포는 정규인데 의존구조가 전혀 다른 결합분포를 코퓰라(copula, 주변분포는 그대로 두고 의존구조만 따로 정해 주는 함수)로 얼마든지 만들 수 있다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff hard" title="어려움"></span>
$\boldsymbol\Sigma^{-1}$을 직접 계산해 이변량 정규밀도를 $\rho$로 명시적으로 쓰고, 지수 안의 식이 $\rho = 0$과 $\rho \ne 0$에서 어떻게 달라지는지 설명하라.

</div>

??? success "풀이"
    $2\times2$ 역행렬 공식에서

    $$
    \boldsymbol\Sigma^{-1} = \frac{1}{\sigma_1^2\sigma_2^2(1-\rho^2)}\begin{pmatrix}\sigma_2^2 & -\rho\sigma_1\sigma_2 \\ -\rho\sigma_1\sigma_2 & \sigma_1^2\end{pmatrix}
    $$

    이다. $z_i = (x_i-\mu_i)/\sigma_i$로 표준화하면 이차형식이

    $$
    (\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu) = \frac{z_1^2 - 2\rho z_1 z_2 + z_2^2}{1-\rho^2}
    $$

    로 정리된다. 따라서

    $$
    f(x_1,x_2) = \frac{1}{2\pi\sigma_1\sigma_2\sqrt{1-\rho^2}}\exp\!\left\{-\frac{z_1^2 - 2\rho z_1z_2 + z_2^2}{2(1-\rho^2)}\right\}
    $$

    이다.

    **$\rho = 0$이면** 지수가 $-(z_1^2+z_2^2)/2$가 되어 두 인수로 깔끔히 쪼개진다. 이것이 연습문제 2의 독립성이다.

    **$\rho \ne 0$이면** 교차항 $-2\rho z_1z_2$가 살아남는다. 이 항 때문에 지수가 곱으로 분해되지 않고, 바로 그것이 의존성의 정체다. $\rho > 0$이면 $z_1$과 $z_2$가 같은 부호일 때 교차항이 지수를 덜 음수로 만들어(즉 밀도를 높여) 표준화한 $(z_1, z_2)$ 평면에서 타원을 $45^\circ$ 방향으로 기울인다.

    분모의 $1-\rho^2$도 눈여겨볼 만하다. $|\rho|$가 커지면 이 값이 작아져 지수의 절댓값이 커지므로, 장축에서 조금만 벗어나도 밀도가 급격히 떨어진다. 타원이 납작해지는 것이 이 분모의 작용이다.

    완전제곱으로 다시 묶으면

    $$
    z_1^2 - 2\rho z_1z_2 + z_2^2 = (1-\rho^2)z_1^2 + (z_2 - \rho z_1)^2
    $$

    이 되는데, 이 형태가 다음 쪽에서 볼 조건부분포 $X_2 \mid X_1$의 평균 $\rho z_1$과 분산 $1-\rho^2$를 그대로 드러낸다.

---

## 정리하며

**두 변수를 따로따로 아는 것만으로 타원을 그릴 수 있는가?** 그릴 수 없다. 두 분산이 모두 $4$ 로 같아도 상관계수가 $0$ 이면 $95\%$ 타원의 넓이가 $75.29$ 이고, $0.7$ 이면 $53.77$ 로 좁아지면서 기울어진다. **기울기와 넓이를 정하는 것은 무엇인가?** 두 분산과 공분산을 함께 담은 공분산행렬이다. 두 변수가 강하게 얽힐수록 타원은 납작해지고, 그만큼 가운데의 밀도가 높아진다.

이변량 정규분포는 평균벡터 $\boldsymbol\mu$ 와 공분산행렬 $\boldsymbol\Sigma$ 로 완전히 결정된다.

- **모양은 전적으로 $\boldsymbol\Sigma$ 가 정한다.** 등밀도 등고선이 타원이고, $\rho=0$ 이면 축에 나란한 타원(두 분산까지 같으면 원), $\rho\ne0$ 이면 기울어진 타원이다. $|\rho|$ 가 1 에 가까울수록 타원이 납작해진다.
- **지수 안의 $(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$ 가 마할라노비스 거리의 제곱**이다. 상관을 고려한 거리이며, 이 값이 일정한 곳이 곧 등고선이다.
- **결합정규이면 무상관이 곧 독립이다.** $\rho=0$ 이면 밀도가 두 일변량 밀도의 곱으로 쪼개진다. 일반 분포에서는 성립하지 않는 특별한 성질이며([3.4절 독립성과 무상관성의 차이](../../ch03/rv/independence_vs_zero_corr.md)), 주변분포가 각각 정규인 것만으로는 부족하고 **결합**정규여야 한다.
- **$\boldsymbol\Sigma$ 는 양의 정부호여야 한다.** 그렇지 않으면 역행렬도 밀도도 존재하지 않는다. 2차원에서는 두 분산이 양수일 때 이 조건이 $|\rho| < 1$ 과 같고(연습문제 6), 상관계수를 임의로 정할 수 없는 이유가 그것이다.

이어지는 두 절이 이 분포를 두 방향에서 해부한다. **조건부분포**는 한 변수를 고정했을 때 남는 분포를 보고, **고유분해**는 타원의 축을 직접 찾는다.

다음 절 **[2차원 정규분포 조건부분포](gaussian_2d_conditionals.md)**부터 시작한다. 회귀직선이 어디서 나오는지가 거기서 드러난다.
