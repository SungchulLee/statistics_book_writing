# 양의 정부호 행렬

## 개요

$f(x,\, y) = x^4 + y^4 - 4xy + 1$ 에서 기울기가 $0$ 인 점은 셋이다. $(0,\ 0)$, $(1,\ 1)$, $(-1,\ -1)$.

**이 가운데 어디가 정말 바닥인가?** 기울기가 $0$ 이라고 다 바닥은 아니다. 산을 넘는 고개에서도 기울기는 $0$ 이다. 변수가 둘이면 조금 움직였을 때 값이 늘어나는지를 한 방향이 아니라 모든 방향에 대해 물어야 한다. 방향은 끝없이 많은데 그 물음을 한꺼번에 끝내는 방법이 1절에 있다.

대칭행렬이 0이 아닌 모든 벡터 $\mathbf{x}$에 대해 이차형식 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$을 엄격히 양수로 만들 때 양의 정부호라고 한다. 이 조건은 양의 실수에 대응하는 행렬판이며, $\mathbf{A}$가 가역이고 유일한 촐레스키 분해를 가지며 진짜 내적을 정의함을 보장한다. 통계에서 양의 정부호성은 잘 정의된 공분산행렬(가역이며 밀도를 갖는 다변량 정규분포로 이어진다)과 퇴화한 것을 가르는 기준이다. 이 쪽에서는 정의, 동치인 특성화들, 그리고 촐레스키 분해를 다룬다.

<div class="defn" markdown>

### 정의 1. 양의 정부호와 양의 준정부호 { .dfn }

대칭행렬 $\mathbf{A} \in \mathbb{R}^{n \times n}$이

- 모든 $\mathbf{x} \neq \mathbf{0}$에 대해 $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$이면 **양의 정부호**(positive definite, $\mathbf{A} \succ 0$).
- 모든 $\mathbf{x}$에 대해 $\mathbf{x}^\top\mathbf{A}\mathbf{x} \geq 0$이면 **양의 준정부호**(positive semidefinite, $\mathbf{A} \succeq 0$).
- $-\mathbf{A} \succ 0$이면 **음의 정부호**(negative definite, $\mathbf{A} \prec 0$).
- $\mathbf{x}^\top\mathbf{A}\mathbf{x}$가 양수와 음수를 모두 취하면 **부정부호**(indefinite).

</div>

!!! warning "대칭성을 전제한다"
    대칭이 아닌 행렬에 대해서도 양의 정부호성을 정의하는 문헌이 있지만, 이 책에서는(그리고 통계학의 거의 전부에서는) 양의 정부호성이 언제나 대칭행렬을 가리킨다.

---

## 1. 동치인 특성화

대칭행렬 $\mathbf{A} \in \mathbb{R}^{n \times n}$에 대해 다음 조건들은 서로 동치다.

<div class="thmbox" markdown>

### 정리 1. 양의 정부호성의 동치 조건 { .thm }

다음은 서로 동치다.

1. $\mathbf{A} \succ 0$ (이차형식 조건).
2. $\mathbf{A}$의 모든 고윳값이 엄격히 양수다: $i = 1, \dots, n$에 대해 $\lambda_i > 0$.
3. 모든 **선행 주소행렬식**이 양수다: $k = 1, \dots, n$에 대해 $\det(\mathbf{A}_k) > 0$이며, 여기서 $\mathbf{A}_k$는 왼쪽 위 $k \times k$ 부분행렬이다.
4. $\mathbf{A}$가 **촐레스키 분해**를 갖는다: 대각 성분이 양수인 유일한 하삼각행렬 $\mathbf{L}$에 대해 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$.
5. $\mathbf{A} = \mathbf{B}^\top\mathbf{B}$인 가역행렬 $\mathbf{B}$가 존재한다.

</div>

??? proof "증명"

    **(1) $\Leftrightarrow$ (2).** 스펙트럼 정리에 의해 직교행렬 $\mathbf{Q}$에 대해 $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$이다. $\mathbf{z} = \mathbf{Q}^\top\mathbf{x}$로 두면($\mathbf{Q}$가 직교행렬이므로 $\mathbf{x} \mapsto \mathbf{z}$는 전단사이고 $\mathbf{x} \ne \mathbf{0} \iff \mathbf{z} \ne \mathbf{0}$이다)

    $$
    \mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{z}^\top\boldsymbol{\Lambda}\mathbf{z} = \sum_{i=1}^n \lambda_i z_i^2
    $$

    이다. 이것이 모든 $\mathbf{z} \neq \mathbf{0}$에 대해 양수일 필요충분조건은 모든 $\lambda_i > 0$인 것이다($\mathbf{z} = \mathbf{e}_i$를 넣으면 각 $\lambda_i > 0$이 필요하고, 역은 각 항이 음이 아니며 적어도 하나가 양수라는 데서 나온다).

    **(1) $\Rightarrow$ (3).** $k$를 고정하고 $\mathbf{y} \in \mathbb{R}^k$, $\mathbf{y} \ne \mathbf{0}$을 잡아 $\mathbf{x} = (\mathbf{y}^\top, \mathbf{0}^\top)^\top \in \mathbb{R}^n$으로 늘리면 $\mathbf{x} \ne \mathbf{0}$이고 $\mathbf{y}^\top\mathbf{A}_k\mathbf{y} = \mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$이다. 곧 $\mathbf{A}_k \succ 0$이고, 이미 보인 (2)에 의해 $\mathbf{A}_k$의 고윳값이 모두 양수이므로 $\det(\mathbf{A}_k) > 0$이다.

    **(3) $\Rightarrow$ (1).** $n$에 대한 귀납법. $n = 1$이면 $\det(\mathbf{A}_1) = a_{11} > 0$이 곧 결론이다. $n - 1$까지 성립한다고 하자. $\mathbf{A}$를

    $$
    \mathbf{A} = \begin{pmatrix} \mathbf{A}_{n-1} & \mathbf{b} \\ \mathbf{b}^\top & c \end{pmatrix}
    $$

    로 분할한다. $\mathbf{A}_{n-1}$의 선행 주소행렬식은 $\mathbf{A}$의 것과 같으므로 귀납가정에 의해 $\mathbf{A}_{n-1} \succ 0$이고, 특히 가역이다. 슈어 여인수(Schur complement) $s = c - \mathbf{b}^\top\mathbf{A}_{n-1}^{-1}\mathbf{b}$에 대해 블록 행렬식 공식이 $\det(\mathbf{A}) = \det(\mathbf{A}_{n-1})\, s$를 주므로 $\det(\mathbf{A}) > 0$과 $\det(\mathbf{A}_{n-1}) > 0$에서 $s > 0$이다. 이제 $\mathbf{x} = (\mathbf{u}^\top, t)^\top$에 대해 완전제곱식으로 묶으면

    $$
    \mathbf{x}^\top\mathbf{A}\mathbf{x} = (\mathbf{u} + t\,\mathbf{A}_{n-1}^{-1}\mathbf{b})^\top\mathbf{A}_{n-1}(\mathbf{u} + t\,\mathbf{A}_{n-1}^{-1}\mathbf{b}) + s\,t^2
    $$

    이다. 두 항이 모두 음이 아니고, 합이 0이면 $t = 0$이고 이어서 $\mathbf{u} = \mathbf{0}$이므로 $\mathbf{x} = \mathbf{0}$이다. 따라서 $\mathbf{A} \succ 0$이다.

    **(2) $\Rightarrow$ (4).** 역시 위 분할과 귀납법을 쓴다. (2)이면 이미 보인 대로 (1)과 (3)도 성립하므로 $\mathbf{A}_{n-1} \succ 0$이고(귀납가정을 적용할 수 있다) 앞 단락의 슈어 여인수 $s$가 양수다. $\mathbf{A}_{n-1} = \mathbf{L}_{n-1}\mathbf{L}_{n-1}^\top$을 이미 얻었다고 하고 $\mathbf{L}_{n-1}\boldsymbol{\ell} = \mathbf{b}$를 풀면($\mathbf{L}_{n-1}$은 대각이 양수인 삼각행렬이라 가역이다) $c - \boldsymbol{\ell}^\top\boldsymbol{\ell} = c - \mathbf{b}^\top\mathbf{A}_{n-1}^{-1}\mathbf{b} = s > 0$이므로

    $$
    \mathbf{L} = \begin{pmatrix} \mathbf{L}_{n-1} & \mathbf{0} \\ \boldsymbol{\ell}^\top & \sqrt{s} \end{pmatrix}
    $$

    이 대각 성분이 양수인 하삼각행렬이고 $\mathbf{L}\mathbf{L}^\top = \mathbf{A}$다. 유일성은 같은 귀납 단계에서 나온다. $\boldsymbol{\ell}$은 가역행렬 $\mathbf{L}_{n-1}$에 의해 유일하게 결정되고, 마지막 대각 성분은 $\sqrt{s} > 0$으로 부호까지 정해진다.

    **(4) $\Rightarrow$ (5).** $\mathbf{B} = \mathbf{L}^\top$로 두면 된다. $\mathbf{L}$의 대각 성분이 모두 0이 아니므로 $\mathbf{B}$는 가역이다.

    **(5) $\Rightarrow$ (1).** $\mathbf{B}$가 가역이므로 $\mathbf{x} \ne \mathbf{0}$이면 $\mathbf{B}\mathbf{x} \ne \mathbf{0}$이고

    $$
    \mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{x}^\top\mathbf{B}^\top\mathbf{B}\mathbf{x} = \lVert\mathbf{B}\mathbf{x}\rVert^2 > 0
    $$

    이다. 이로써 (1) $\Leftrightarrow$ (2), (1) $\Leftrightarrow$ (3), (2) $\Rightarrow$ (4) $\Rightarrow$ (5) $\Rightarrow$ (1)의 고리가 닫혀 다섯 조건이 모두 동치다. $\square$

!!! warning "양의 준정부호는 *선행* 주소행렬식으로 판정되지 않는다"
    정리 1 의 조건들을 양의 준정부호로 옮길 때 부등호만 완화하면 된다고 생각하기 쉽지만, 조건마다 사정이 다르다.

    - **조건 2 는 그대로 옮겨간다.** $\mathbf{A} \succeq 0$일 필요충분조건은 모든 고윳값이 $\lambda_i \ge 0$인 것이다. 위 증명의 (1) $\Leftrightarrow$ (2) 논법에서 부등호만 바꾸면 된다.
    - **조건 3 은 옮겨가지 않는다.** $\mathbf{A} = \operatorname{diag}(0, -1)$의 선행 주소행렬식은 $\det(\mathbf{A}_1) = 0$, $\det(\mathbf{A}_2) = 0$으로 둘 다 $\ge 0$이지만 $\mathbf{A}$는 양의 준정부호가 아니다. $\mathbf{x} = (0, 1)^\top$에서 $\mathbf{x}^\top\mathbf{A}\mathbf{x} = -1 < 0$이고 고윳값이 $0, -1$이다. 올바른 판정법은 **모든 주소행렬식** — 행과 열에서 같은 첨자 집합을 골라 만든 $2^n - 1$개의 부분행렬식 — 이 $\ge 0$인 것이다. 위 예에서는 첨자 $\{2\}$를 고른 주소행렬식 $-1 < 0$이 걸러낸다. 선행 주소행렬식만으로 충분한 것은 **엄격한** 부등호(실베스터 판정법)일 때뿐이다.
    - **조건 4 는 유일성을 잃는다.** 양의 준정부호 행렬도 대각 성분이 음이 아닌 하삼각행렬 $\mathbf{L}$로 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$을 만들 수 있지만, 대각에 0 이 나타나면 $\mathbf{L}$이 유일하지 않다. $\mathbf{A} = \operatorname{diag}(0, 1)$의 경우 임의의 $t \in [-1, 1]$에 대해 $\mathbf{L} = \begin{pmatrix} 0 & 0 \\ t & \sqrt{1 - t^2}\end{pmatrix}$이 모두 $\mathbf{L}\mathbf{L}^\top = \mathbf{A}$를 만족한다. 유일한 촐레스키 분해는 엄격한 양의 정부호성에 딸린 것이다.
    - **조건 5 는 완화가 통한다.** $\mathbf{A} \succeq 0$일 필요충분조건은 $\mathbf{A} = \mathbf{B}^\top\mathbf{B}$인 (계수 부족이어도 되는) 행렬 $\mathbf{B}$가 존재하는 것이다. 이것이 바로 다음 쪽 **[그람 행렬](gram_matrices.md)** 이야기다.

<div class="aibox" markdown>

**AI로 보는 통계학 1.** 기울기가 $0$ 이라고 바닥은 아니다

정리 1 은 「모든 방향에서 $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ 인가」를 **선행 주소행렬식의 부호**로 판정한다(조건 3). $2\times2$ 이면 그 판정이 $\det\mathbf{A}_1 > 0$ 과 $\det\mathbf{A}_2 > 0$ 이라는 두 줄로 끝난다. 기계가 손실을 줄여 가는 자리에서 이 두 줄이 그대로 쓰인다.

배우는 일은 손실을 가장 작게 만드는 일이고, 기울기가 $0$ 인 자리를 찾는 데까지는 어렵지 않다. 문제는 그 다음이다 — **그 자리가 정말 바닥인가.** 변수가 둘 이상이면 「조금 움직였을 때 값이 늘어나는가」를 **한 방향이 아니라 모든 방향에 대해** 물어야 한다. 그런데 움직인 방향을 $(u,\ v)$ 라 두면 그 물음은 $u$ 와 $v$ 에 관한 **이차형식이 늘 양수인가**가 되고, 그 순간 정리 1 이 그대로 쓸 수 있는 도구가 된다.

$f(x,y)=x^{4}+y^{4}-4xy+1$ 로 해 보자. 점 $(x,\ y)$ 에서 $(u,\ v)$ 만큼 움직였을 때 늘어나는 양에서 이차항만 남기고 $2$ 를 곱하면(양수배는 부호를 바꾸지 않으므로 「늘 양수인가」라는 물음은 그대로다)

$$
q(u,\ v)=12x^{2}u^{2}-8uv+12y^{2}v^{2}
=\begin{pmatrix}u & v\end{pmatrix}
\begin{pmatrix}12x^{2} & -4\\ -4 & 12y^{2}\end{pmatrix}
\begin{pmatrix}u\\ v\end{pmatrix}
$$

이고, 가운데 대칭행렬 $\mathbf{A}$ 가 정의 1 이 말하는 그 행렬이다. 이 $\mathbf{A}$ 는 $f$ 의 헤세행렬(Hessian matrix)이고, 기울기가 $0$ 인 점에서 헤세행렬이 양의 정부호이면 그 점은 엄격한 극소점, 부정부호이면 안장점이다(2계 판정법). 여기에 정리 1 을 걸면 된다.

```python
def thm1(x, y):
    """정리 1 의 조건 3(선행 주소행렬식)을 q 의 행렬 A 에 그대로 쓴다."""
    a11, a12, a22 = 12*x*x, -4.0, 12*y*y     # q(u,v) = (u v) A (u v)^T
    d1 = a11                                 # det(A_1)
    d2 = a11*a22 - a12*a12                   # det(A_2)
    return d1, d2, (d1 > 0 and d2 > 0)

import math
f = lambda x, y: x**4 + y**4 - 4*x*y + 1
# 기울기가 0 인 점 — 4x^3=4y, 4y^3=4x 에서 x^9=x
print("     점       det A₁    det A₂   정리 1   f(점)    둘레 여덟 방향의 최솟값")
for x, y in [(0.0, 0.0), (1.0, 1.0), (-1.0, -1.0)]:
    d1, d2, ok = thm1(x, y)
    e = 0.05
    around = min(f(x + e*math.cos(k*math.pi/4), y + e*math.sin(k*math.pi/4))
                 for k in range(8))
    print(f" ({x:4.1f},{y:4.1f}) {d1:8.1f} {d2:9.1f}   {'통과' if ok else '탈락'}"
          f" {f(x,y):8.3f} {around:16.3f}")
```

출력:

```text
     점       det A₁    det A₂   정리 1   f(점)    둘레 여덟 방향의 최솟값
 ( 0.0, 0.0)      0.0     -16.0   탈락    1.000            0.995
 ( 1.0, 1.0)     12.0     128.0   통과   -1.000           -0.990
 (-1.0,-1.0)     12.0     128.0   통과   -1.000           -0.990
```

세 자리 모두 기울기가 $0$ 이다. 그런데 정리 1 은 $(0,\ 0)$ 만 **탈락**시킨다. 실제로 그 둘레 여덟 방향의 최솟값이 $0.995$ 로 $f(0,\ 0)=1$ 보다 **낮다** — 내려갈 길이 아직 있다는 뜻이다. 나머지 두 자리는 둘레 값이 모두 더 높아, 정리 1 이 내린 판정(엄격한 극소점)과 맞는다. 여덟 방향을 찍어 본 것은 확인일 뿐이고, 판정 자체는 2계 판정법이 한다. 주소행렬식 둘의 부호가 그 차이를 갈라 준다. 특히 $(0,\ 0)$ 에서는 $\det\mathbf{A}_2=-16 < 0$ 이라 $\mathbf{A}$ 가 **부정부호**인데, 이것이 바로 아래 「그림으로 보기」의 셋째 판 — 올라가는 방향과 내려가는 방향이 함께 있는 안장 — 이다.

다만 정리 1 이 통과시켜도 그것은 **그 자리 근처에서만** 바닥이라는 말이다. 멀리 떨어진 곳에 더 낮은 자리가 있는지는 말해 주지 않는다. 이 함수에서도 $(1,\ 1)$ 과 $(-1,\ -1)$ 이 둘 다 통과하는데, 둘 중 어디에 닿을지는 어디서 출발했느냐가 정한다.

</div>

### 그림으로 보기 — 이차형식은 곡면이다
이차형식 $q(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$는 평면 위의 각 점에 수 하나를 얹는 함수이므로 곡면으로 그릴 수 있다. 양의 정부호·양의 준정부호·부정부호라는 구분은 결국 그 곡면이 어떤 모양인가에 대한 이름이다.

![이차형식의 그릇 모양](./img/quadratic_form_shapes.png)

왼쪽은 양의 정부호다. $\mathbf{A} = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix}$의 고윳값은 $(9 \pm \sqrt{17})/2$, 대략 $6.56$과 $2.44$로 둘 다 양수다. 위의 증명이 보인 $q = \lambda_1 z_1^2 + \lambda_2 z_2^2$에서 두 계수가 모두 양수이므로 어느 방향으로 나아가도 값이 올라간다. 곡면은 원점에서만 바닥에 닿는 그릇이고, 등고선은 닫힌 타원이다. 이 타원이 곧 신뢰타원이고 마할라노비스 거리의 등거리선이다.

가운데는 양의 준정부호다. $\mathbf{A} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$의 고윳값은 $2$와 $0$이고 $q = (x_1 + x_2)^2$이다. 고윳값 하나가 $0$이 되면 그 방향으로는 곡면이 전혀 올라가지 않아 그릇이 골짜기로 납작해진다. 검은 점선이 그 바닥, 곧 $x_2 = -x_1$인 직선이며 그 위에서는 어디서나 $q = 0$이다. 등고선도 닫히지 않고 평행한 직선이 된다. **공분산행렬이 이 모양이면 자료가 한 직선 위에 갇혀 있다는 뜻이고, $\det = 0$이라 역행렬도 밀도도 존재하지 않는다.**

오른쪽은 부정부호다. $\mathbf{A} = \begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}$의 고윳값은 $3$과 $-1$이다. 부호가 엇갈리면 어떤 방향으로는 올라가고($\lambda = 3$의 고유벡터 $(1,1)^\top$ 방향) 어떤 방향으로는 내려가($\lambda = -1$의 고유벡터 $(1,-1)^\top$ 방향) 곡면이 안장이 된다. 주황으로 칠한 곳이 $q < 0$인 영역이고, 두 검은 점선이 $q = 0$인 두 직선 $x_1 = (-2 \pm \sqrt{3})\,x_2$이다. 등고선은 쌍곡선이라 중심을 에워싸지 못한다. 대각 성분이 모두 양수인데도 양의 정부호가 아닐 수 있다는 연습문제 3의 경고가 이 그림이다.

세 판을 가르는 것은 성분이 아니라 고윳값의 부호다. 선행 주소행렬식도 촐레스키도 결국 이 부호를 다른 방식으로 확인하는 절차이며, 통계에서 "$\boldsymbol{\Sigma} \succ 0$을 요구한다"는 말은 그림의 첫째 판만 허용하겠다는 뜻이다.

---

## 2. 촐레스키 분해

<div class="defn" markdown>

### 정의 2. 촐레스키 분해 { .dfn }

양의 정부호 행렬 $\mathbf{A}$의 **촐레스키 분해**(Cholesky decomposition)는 유일한 인수분해

$$
\mathbf{A} = \mathbf{L}\mathbf{L}^\top
$$

이며, 여기서 $\mathbf{L}$은 대각 성분이 엄격히 양수인 하삼각행렬이다.

</div>

촐레스키 분해는 양수의 제곱근을 취하는 것에 대응하는 행렬판이다. 수치적으로 안정적이고 대략 $n^3/3$번의 연산이 필요하며(일반적인 $\mathbf{LU}$ 분해의 절반 비용), 양의 정부호 행렬이 관여하는 연립방정식을 푸는 데 선호되는 방법이다.

### 2×2 로 판정해 본다

행렬

$$
\mathbf{A} = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix}
$$

에 대해,

**고윳값 확인:** 고윳값은 $\lambda^2 - 9\lambda + 16 = 0$을 만족하므로 $\lambda = (9 \pm \sqrt{17})/2$이다. 둘 다 양수이므로(대략 6.56과 2.44) $\mathbf{A} \succ 0$이다.

**선행 주소행렬식:** $\det(\mathbf{A}_1) = 4 > 0$이고 $\det(\mathbf{A}_2) = 16 > 0$이다. 둘 다 양수이므로 양의 정부호성이 확인된다.

**촐레스키 분해:** $\mathbf{L}$에 대해 푼다.

$$
\begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix} = \begin{pmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{pmatrix}\begin{pmatrix} l_{11} & l_{21} \\ 0 & l_{22} \end{pmatrix}
$$

$l_{11}^2 = 4$에서 $l_{11} = 2$, $l_{21}l_{11} = 2$에서 $l_{21} = 1$, $l_{21}^2 + l_{22}^2 = 5$에서 $l_{22} = 2$이다. 따라서

$$
\mathbf{L} = \begin{pmatrix} 2 & 0 \\ 1 & 2 \end{pmatrix}
$$

이다.

---

## 3. 양의 정부호성은 어떤 연산에서 살아남는가

### 양의 정부호 행렬은 가역이다

$\mathbf{A} \succ 0$이면 모든 고윳값이 양수이므로 $\det(\mathbf{A}) = \prod_i \lambda_i > 0$이다. 따라서 $\mathbf{A}$는 가역이고 $\mathbf{A}^{-1}$도 양의 정부호다(그 고윳값이 $1/\lambda_i > 0$이므로).

### 합과 스칼라배

$\mathbf{A} \succ 0$이고 $\mathbf{B} \succ 0$이면 $\mathbf{A} + \mathbf{B} \succ 0$이고, 임의의 $c > 0$에 대해 $c\mathbf{A} \succ 0$이다. 양의 정부호 행렬 전체의 집합은 열린 볼록뿔(open convex cone)을 이룬다 — 합과 양수배에 닫혀 있다는 뜻이다.

<div class="thmbox" markdown>

### 정리 2. 합동변환은 양의 정부호성을 보존한다 { .thm }

$\mathbf{A} \succ 0$이고 $\mathbf{B}$가 $\operatorname{rank}(\mathbf{B}) = m$인 $n \times m$ 행렬이면 $\mathbb{R}^{m \times m}$에서

$$
\mathbf{B}^\top\mathbf{A}\mathbf{B} \succ 0
$$

이다.

</div>

??? proof "증명"

    $\mathbb{R}^m$의 임의의 $\mathbf{y} \neq \mathbf{0}$에 대해 $\mathbf{x} = \mathbf{B}\mathbf{y}$로 두자. $\mathbf{B}$가 완전 열계수를 가지므로 $\mathbf{x} \neq \mathbf{0}$이고, 따라서 $\mathbf{y}^\top(\mathbf{B}^\top\mathbf{A}\mathbf{B})\mathbf{y} = \mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$이다. $\square$

    이 결과가 $\mathbf{X}$가 완전 열계수를 가질 때 $\mathbf{X}^\top\mathbf{X}$가 양의 정부호인 이유를 설명한다. $\mathbf{I}_n \succ 0$을 $\mathbf{X}$로 합동변환한 것이기 때문이다.

### 슈어 여인수

대칭 양의 정부호 행렬을

$$
\mathbf{M} = \begin{pmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{B}^\top & \mathbf{C} \end{pmatrix} \succ 0
$$

으로 분할하면 **슈어 여인수** $\mathbf{S} = \mathbf{C} - \mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B}$도 양의 정부호다. $\mathbf{A}$는 $\mathbf{M}$의 왼쪽 위 블록이므로 정리 1 증명의 (1) $\Rightarrow$ (3)과 같은 논법으로 양의 정부호이고 가역이다. $\mathbf{y} \ne \mathbf{0}$에 대해 $\mathbf{x} = \bigl(-(\mathbf{A}^{-1}\mathbf{B}\mathbf{y})^\top, \mathbf{y}^\top\bigr)^\top \ne \mathbf{0}$을 넣으면 $\mathbf{x}^\top\mathbf{M}\mathbf{x} = \mathbf{y}^\top\mathbf{S}\mathbf{y}$이므로 $\mathbf{y}^\top\mathbf{S}\mathbf{y} > 0$이다. 슈어 여인수는 다변량 정규분포의 조건부 분산에 등장한다.

---

## 4. 통계와의 연결 — 공분산행렬은 언제나 양의 준정부호다
### 공분산행렬

공분산행렬 $\boldsymbol{\Sigma} = E[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top]$는 언제나 양의 준정부호다. 양의 정부호일 필요충분조건은 $\mathbf{X}$의 어떤 성분도 (상수항을 포함해) 나머지 성분들의 선형결합으로 확률 1로 정확히 쓰이지 않는 것, 곧 $\mathbf{a} \ne \mathbf{0}$인 어떤 $\mathbf{a}$에 대해서도 $\mathbf{a}^\top\mathbf{X}$가 상수가 아닌 것이다($\operatorname{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a}$이기 때문이다). $\boldsymbol{\Sigma} \succ 0$이면 다변량 정규밀도가 잘 정의된다.

$$
f(\mathbf{x}) = \frac{1}{(2\pi)^{p/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\Bigl(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})\Bigr)
$$

$\boldsymbol{\Sigma}$의 양의 정부호성이 $|\boldsymbol{\Sigma}| > 0$을 보장하고(정규화 상수가 유한하다), $\boldsymbol{\Sigma}^{-1}$도 양의 정부호라 지수부가 $\mathbf{x} \ne \boldsymbol{\mu}$에서 언제나 음수가 된다(밀도가 모든 방향으로 감쇠한다).

### 최소제곱해의 존재

최소제곱추정량 $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$은 $\mathbf{X}^\top\mathbf{X}$가 가역이어야 한다. $\mathbf{X}^\top\mathbf{X}$는 언제나 양의 준정부호이므로, 가역(양의 정부호)이 되는 것은 정확히 $\mathbf{X}$가 완전 열계수를 가질 때다.

### 마할라노비스 거리

마할라노비스 거리 $d^2 = (\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})$은 $\boldsymbol{\Sigma}^{-1}$에 대한 이차형식이고, $\boldsymbol{\Sigma}$가 양의 정부호이면 $\boldsymbol{\Sigma}^{-1}$도 양의 정부호다. 이 덕분에 $d^2 \geq 0$이고 등호는 $\mathbf{x} = \boldsymbol{\mu}$에서만 성립하여, 진짜 거리에 준하는 측도가 된다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
선행 주소행렬식 기준을 이용해 $\mathbf{A} = \begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}$이 양의 정부호인지 판정하라.

</div>

??? success "풀이"
    선행 주소행렬식은 다음과 같다.

    - 첫 번째 선행 주소행렬식: $a_{11} = 4 > 0$
    - 두 번째 선행 주소행렬식: $\det(\mathbf{A}) = 4 \times 3 - 2 \times 2 = 12 - 4 = 8 > 0$

    모든 선행 주소행렬식이 엄격히 양수이므로 $\mathbf{A}$는 양의 정부호다. 동등하게 고윳값은 $\lambda = \frac{7 \pm \sqrt{49 - 32}}{2} = \frac{7 \pm \sqrt{17}}{2}$이며 둘 다 양수다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
$\mathbf{A} = \begin{pmatrix} 4 & 6 \\ 6 & 13 \end{pmatrix}$의 촐레스키 분해 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$를 구하라.

</div>

??? success "풀이"
    $\mathbf{L}\mathbf{L}^\top = \mathbf{A}$가 되는 하삼각행렬 $\mathbf{L} = \begin{pmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{pmatrix}$을 찾는다.

    $l_{11}^2 = 4$에서 $l_{11} = 2$.

    $l_{21} l_{11} = 6$에서 $l_{21} = 3$.

    $l_{21}^2 + l_{22}^2 = 13$에서 $9 + l_{22}^2 = 13$이므로 $l_{22} = 2$.

    $$
    \mathbf{L} = \begin{pmatrix} 2 & 0 \\ 3 & 2 \end{pmatrix}
    $$

    확인: $\mathbf{L}\mathbf{L}^\top = \begin{pmatrix} 4 & 6 \\ 6 & 13 \end{pmatrix} = \mathbf{A}$.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
$\mathbf{A}$가 양의 정부호이면 모든 대각 성분 $a_{ii} > 0$임을 증명하라.

</div>

??? success "풀이"
    $\mathbf{e}_i$를 $i$번째 표준기저벡터라 하자($i$번째 자리가 $1$이고 나머지는 $0$). $\mathbf{e}_i \neq \mathbf{0}$이고 $\mathbf{A}$가 양의 정부호이므로

    $$
    \mathbf{e}_i^\top \mathbf{A} \mathbf{e}_i > 0
    $$

    이다. 그런데 $\mathbf{e}_i^\top \mathbf{A} \mathbf{e}_i = a_{ii}$이므로 모든 $i$에 대해 $a_{ii} > 0$이다. 역은 성립하지 않음에 유의하라. 대각 성분이 양수라고 양의 정부호성이 보장되지는 않는다(예를 들어 $\begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}$은 대각 성분이 양수지만 고윳값이 $3$과 $-1$이다).

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff med" title="중간"></span>
어떤 공분산행렬 $\boldsymbol{\Sigma}$의 고윳값이 $\lambda_1 = 0.01$과 $\lambda_2 = 100$이다. $\boldsymbol{\Sigma}$는 양의 정부호인가? $\boldsymbol{\Sigma}^{-1}$을 계산할 때의 실무적 함의를 논하라.

</div>

??? success "풀이"
    그렇다. 두 고윳값이 모두 엄격히 양수이므로 $\boldsymbol{\Sigma}$는 양의 정부호다. 그러나 조건수가 $\kappa = \lambda_{\max}/\lambda_{\min} = 100/0.01 = 10{,}000$으로 매우 크다.

    실무적 함의는 다음과 같다.

    - **수치적 불안정:** $\boldsymbol{\Sigma}^{-1}$을 계산할 때의 부동소수 오차가 조건수만큼 증폭된다. $\boldsymbol{\Sigma}^{-1}$의 고윳값 $1/\lambda_1 = 100$이 상당히 손상될 수 있다.
    - **거의 특이:** 가장 작은 고윳값 방향으로는 자료가 거의 퍼지지 않는다. 두 변수의 척도가 비슷하다면 이는 두 변수가 거의 완벽하게 상관되어 있다는 뜻이다. 다만 $\operatorname{diag}(0.01, 100)$처럼 상관이 0 인데 척도만 크게 다른 행렬도 같은 고윳값을 가지므로, 조건수만으로 상관을 단정할 수는 없다.
    - **대응책:** 명시적인 역행렬 대신 촐레스키 분해를 쓰거나, 정칙화(능형회귀(ridge regression))를 적용하거나, 적절한 경우 유사역행렬을 쓴다.

---

<div class="drillbox" markdown>

**연습문제 5.** <span class="diff med" title="중간"></span>
$\boldsymbol{\Sigma}$가 양의 정부호이면 마할라노비스 거리 $d^2(\mathbf{x}) = (\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})$이 0일 필요충분조건이 $\mathbf{x} = \boldsymbol{\mu}$임을 증명하라.

</div>

??? success "풀이"
    $\boldsymbol{\Sigma}$가 양의 정부호이므로 $\boldsymbol{\Sigma}^{-1}$도 양의 정부호다(그 고윳값이 $1/\lambda_i > 0$이다).

    $\mathbf{z} = \mathbf{x} - \boldsymbol{\mu}$로 두면 $d^2 = \mathbf{z}^\top\boldsymbol{\Sigma}^{-1}\mathbf{z}$이다.

    $\boldsymbol{\Sigma}^{-1}$의 양의 정부호성에 의해 모든 $\mathbf{z}$에 대해 $\mathbf{z}^\top\boldsymbol{\Sigma}^{-1}\mathbf{z} \geq 0$이고, 등호는 $\mathbf{z} = \mathbf{0}$일 때에 한해 성립한다.

    따라서 $d^2 = 0$일 필요충분조건은 $\mathbf{x} - \boldsymbol{\mu} = \mathbf{0}$, 즉 $\mathbf{x} = \boldsymbol{\mu}$이다. 이는 마할라노비스 거리가 (정치성을 만족하는) 제대로 된 거리에 준하는 측도임을 확인해 준다.

---

<div class="drillbox" markdown>

**연습문제 6.** <span class="diff med" title="중간"></span>
$\mathbf{A}$가 양의 정부호이면 $\mathbf{A}^{-1}$도 양의 정부호임을 보여라. 또 $\mathbf{A}^{1/2}$(제곱근 행렬)이 존재함을 보여라.

</div>

??? success "풀이"
    **역행렬.** $\mathbf{A}$가 양의 정부호이면 가역이다. 임의의 $\mathbf{x} \neq \mathbf{0}$에 대해 $\mathbf{y} = \mathbf{A}^{-1}\mathbf{x}$로 두면 $\mathbf{y} \neq \mathbf{0}$이고

    $$
    \mathbf{x}^\top\mathbf{A}^{-1}\mathbf{x} = (\mathbf{A}\mathbf{y})^\top\mathbf{A}^{-1}(\mathbf{A}\mathbf{y}) = \mathbf{y}^\top\mathbf{A}\mathbf{y} > 0
    $$

    이다($\mathbf{A}$의 대칭성을 썼다). 고윳값으로 보면 더 분명하다. $\mathbf{A}$의 고윳값이 $\lambda_i > 0$이면 $\mathbf{A}^{-1}$의 고윳값은 $1/\lambda_i > 0$이다.

    **제곱근.** 스펙트럼 분해 $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$에서 모든 $\lambda_i > 0$이므로 $\sqrt{\lambda_i}$가 실수로 정의된다.

    $$
    \mathbf{A}^{1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}^\top,
    \qquad \boldsymbol{\Lambda}^{1/2} = \operatorname{diag}(\sqrt{\lambda_1}, \dots, \sqrt{\lambda_n})
    $$

    로 두면 $(\mathbf{A}^{1/2})^2 = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \mathbf{A}$이고, $\mathbf{A}^{1/2}$ 자신도 대칭 양의 정부호다.

    ```python
    import numpy as np

    A = np.array([[4., 2.], [2., 3.]])
    lam, Q = np.linalg.eigh(A)

    A_half = Q @ np.diag(np.sqrt(lam)) @ Q.T
    print("A^(1/2) =\n", A_half.round(6))
    print("제곱하면 A 인가:", np.allclose(A_half @ A_half, A))
    print("A^-1 의 고윳값:", np.linalg.eigvalsh(np.linalg.inv(A)).round(6))
    ```

    출력:

    ```
    A^(1/2) =
     [[1.919366 0.562169]
     [0.562169 1.638281]]
    제곱하면 A 인가: True
    A^-1 의 고윳값: [0.179806 0.695194]
    ```

    제곱근 행렬은 **백색화**(whitening)에 쓰인다. $\mathbf{X}$의 평균이 $\boldsymbol{\mu}$이고 공분산이 $\boldsymbol{\Sigma}$일 때(이를 $\mathbf{X} \sim (\boldsymbol{\mu}, \boldsymbol{\Sigma})$로 적는다) $\boldsymbol{\Sigma}^{-1/2}(\mathbf{X}-\boldsymbol{\mu})$의 공분산은 $\mathbf{I}$가 된다. 마할라노비스 거리가 이 변환 뒤의 유클리드 거리와 같다는 것도 여기서 나온다.

---

<div class="drillbox" markdown>

**연습문제 7.** <span class="diff med" title="중간"></span>
$\mathbf{A}$, $\mathbf{B}$가 양의 정부호이면 $\mathbf{A} + \mathbf{B}$도 양의 정부호임을 보여라. 그렇다면 곱 $\mathbf{A}\mathbf{B}$는 어떠한가?

</div>

??? success "풀이"
    **합.** 임의의 $\mathbf{x} \neq \mathbf{0}$에 대해

    $$
    \mathbf{x}^\top(\mathbf{A}+\mathbf{B})\mathbf{x} = \underbrace{\mathbf{x}^\top\mathbf{A}\mathbf{x}}_{>0} + \underbrace{\mathbf{x}^\top\mathbf{B}\mathbf{x}}_{>0} > 0
    $$

    이고 $(\mathbf{A}+\mathbf{B})^\top = \mathbf{A}+\mathbf{B}$이므로 양의 정부호다. 같은 논법으로 양의 정부호 + 양의 준정부호도 양의 정부호다.

    **곱은 그렇지 않다.** 문제는 $\mathbf{A}\mathbf{B}$가 **대칭이 아닐 수 있다**는 데 있다. 양의 정부호성은 대칭행렬에 대해 정의되므로 곱은 애초에 후보가 되지 못한다.

    ```python
    import numpy as np

    A = np.array([[2., 1.], [1., 2.]])
    B = np.array([[3., -1.], [-1., 1.]])
    AB = A @ B

    print("A, B 양의 정부호:", np.linalg.eigvalsh(A).min() > 0, np.linalg.eigvalsh(B).min() > 0)
    print("A+B 의 고윳값:", np.linalg.eigvalsh(A + B).round(4))
    print("\nAB =\n", AB)
    print("AB 가 대칭인가:", np.allclose(AB, AB.T))
    print("AB 의 고윳값:", np.linalg.eigvals(AB).round(4))
    ```

    출력:

    ```
    A, B 양의 정부호: True True
    A+B 의 고윳값: [3. 5.]

    AB =
     [[ 5. -1.]
     [ 1.  1.]]
    AB 가 대칭인가: False
    AB 의 고윳값: [4.7321 1.2679]
    ```

    다만 곱의 고윳값은 모두 양수다. $\mathbf{A}\mathbf{B}$가 $\mathbf{A}^{1/2}\mathbf{B}\mathbf{A}^{1/2}$(대칭 양의 정부호)와 닮았기 때문이다. **고윳값은 양수지만 대칭이 아니므로 양의 정부호 행렬은 아니다.**

---

<div class="drillbox" markdown>

**연습문제 8.** <span class="diff med" title="중간"></span>
세 변수의 상관계수가 모두 $\rho$로 같다고 하자. 이 행렬이 올바른 상관행렬이 되기 위한 $\rho$의 범위를 구하라. $\rho = -0.8$은 가능한가?

</div>

??? success "풀이"
    상관행렬은 반드시 **양의 준정부호**여야 한다. $p$ 변수의 등상관행렬 $\mathbf{R} = (1-\rho)\mathbf{I} + \rho\mathbf{J}$($\mathbf{J}$는 성분이 모두 $1$인 행렬)의 고윳값은 잘 알려져 있다.

    - $1 + (p-1)\rho$ (중복도 1, 고유벡터 $\mathbf{1}$)
    - $1 - \rho$ (중복도 $p-1$)

    $p = 3$이면 고윳값이 $1 + 2\rho$와 $1 - \rho$(중복도 2)다. 둘 다 음이 아니려면

    $$
    1 + 2\rho \ge 0 \;\text{ 그리고 }\; 1 - \rho \ge 0
    \quad\Longrightarrow\quad -\tfrac{1}{2} \le \rho \le 1
    $$

    이다. 따라서 **$\rho = -0.8$은 불가능하다.**

    ```python
    import numpy as np

    for rho in (-0.8, -0.6, -0.5, 0.5, 0.9):
        R = np.full((3, 3), rho)
        np.fill_diagonal(R, 1.)
        ev = np.linalg.eigvalsh(R)
        print(f"rho={rho:>5}:  최소 고윳값 {ev.min():+.4f}   "
              f"{'유효' if ev.min() >= -1e-12 else '유효하지 않음'}")
    ```

    출력:

    ```
    rho= -0.8:  최소 고윳값 -0.6000   유효하지 않음
    rho= -0.6:  최소 고윳값 -0.2000   유효하지 않음
    rho= -0.5:  최소 고윳값 -0.0000   유효
    rho=  0.5:  최소 고윳값 +0.5000   유효
    rho=  0.9:  최소 고윳값 +0.1000   유효
    ```

    **직관.** 셋이 서로 강하게 음의 상관을 갖는 것은 불가능하다. $X_1$이 $X_2$와 반대로 움직이고 $X_2$가 $X_3$과 반대로 움직이면, $X_1$과 $X_3$은 오히려 **같이** 움직이는 경향이 생긴다. 변수가 많아질수록 제약은 더 강해져 하한이 $-1/(p-1)$이 된다.

    **실무적 함의.** 전문가에게 상관계수를 개별적으로 물어 행렬을 채우면 양의 준정부호가 깨지기 쉽다. 그런 행렬로는 모의실험도 마할라노비스 거리 계산도 할 수 없다. 가장 가까운 양의 준정부호 행렬로 보정하는 절차가 따로 필요한 이유다.

---

<div class="drillbox" markdown>

**연습문제 9.** <span class="diff med" title="중간"></span>
촐레스키 분해 $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$를 이용해 공분산이 $\boldsymbol{\Sigma}$인 확률벡터를 생성하는 방법을 설명하고 수치로 확인하라.

</div>

??? success "풀이"
    $\mathbf{Z} \sim (\mathbf{0}, \mathbf{I})$이고 $\mathbf{X} = \mathbf{L}\mathbf{Z}$로 두면

    $$
    \operatorname{Var}(\mathbf{X}) = \mathbf{L}\operatorname{Var}(\mathbf{Z})\mathbf{L}^\top = \mathbf{L}\mathbf{I}\mathbf{L}^\top = \mathbf{L}\mathbf{L}^\top = \boldsymbol{\Sigma}
    $$

    이다. 평균을 $\boldsymbol{\mu}$로 옮기려면 $\mathbf{X} = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z}$로 두면 된다.

    ```python
    import numpy as np

    Sigma = np.array([[4., 2.], [2., 3.]])
    L = np.linalg.cholesky(Sigma)

    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200_000, 2))
    X = Z @ L.T                       # 행 벡터 규약이라 L^T 를 곱한다

    print("L =\n", L.round(6))
    print("\n목표 Sigma =\n", Sigma)
    print("모의실험 공분산 =\n", np.cov(X, rowvar=False).round(3))
    ```

    출력:

    ```
    L =
     [[2.       0.      ]
     [1.       1.414214]]

    목표 Sigma =
     [[4. 2.]
     [2. 3.]]
    모의실험 공분산 =
     [[4.013 1.996]
     [1.996 2.997]]
    ```

    표본공분산이 목표와 성분마다 $0.015$ 이내로 맞는다.

    **왜 촐레스키인가.** $\boldsymbol{\Sigma}^{1/2}$(연습문제 6)을 써도 되지만, 촐레스키는 고윳값 분해보다 여러 배 빠르고 삼각행렬이라 곱셈도 싸다. 양의 정부호성이 보장될 때 표준적인 선택이다.

    또한 촐레스키는 **양의 정부호성 판정**에도 쓰인다. `np.linalg.cholesky`는 행렬이 양의 정부호가 아니면 예외를 던지므로, 고윳값을 다 구하는 것보다 빠른 검사가 된다.

---

<div class="drillbox" markdown>

**연습문제 10.** <span class="diff med" title="중간"></span>
$\mathbf{X}$가 완전 열계수를 갖지 않아 $\mathbf{X}^\top\mathbf{X}$가 특이행렬일 때, $\lambda > 0$에 대해 $\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}$는 언제나 양의 정부호임을 보여라.

</div>

??? success "풀이"
    임의의 $\mathbf{v} \neq \mathbf{0}$에 대해

    $$
    \mathbf{v}^\top(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{v}
    = \underbrace{\lVert\mathbf{X}\mathbf{v}\rVert^2}_{\ge 0} + \lambda\underbrace{\lVert\mathbf{v}\rVert^2}_{>0}
    > 0
    $$

    이다. 첫 항이 0이 되더라도($\mathbf{v} \in \ker(\mathbf{X})$) 둘째 항이 엄격히 양수이므로 전체가 양수다. 고윳값으로 보면 $\mathbf{X}^\top\mathbf{X}$의 고윳값 $\lambda_i \ge 0$이 모두 $\lambda_i + \lambda > 0$으로 밀려 올라간다.

    ```python
    import numpy as np

    X = np.array([[1., 2.], [2., 4.], [3., 6.]])     # 두 열이 공선 (계수 1)
    G = X.T @ X
    print("rank(X) =", np.linalg.matrix_rank(X))
    print("X^T X 의 고윳값:", np.linalg.eigvalsh(G).round(6))

    for lam in (0., 0.5, 2.):
        ev = np.linalg.eigvalsh(G + lam * np.eye(2))
        print(f"lambda={lam}: 최소 고윳값 = {ev.min():.6f}")
    ```

    출력:

    ```
    rank(X) = 1
    X^T X 의 고윳값: [-0. 70.]
    lambda=0.0: 최소 고윳값 = -0.000000
    lambda=0.5: 최소 고윳값 = 0.500000
    lambda=2.0: 최소 고윳값 = 2.000000
    ```

    $\mathbf{X}^\top\mathbf{X}$의 최소 고윳값이 0이라 역행렬이 없지만, $\lambda$를 더하면 곧바로 양의 정부호가 되어 역행렬이 존재한다.

    **이것이 능형회귀가 언제나 풀리는 이유다.** 보통최소제곱은 $p > n$이거나 설명변수(explanatory variable)가 완전히 공선이면 해가 유일하지 않지만,

    $$
    \hat{\boldsymbol{\beta}}_{\text{ridge}} = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}
    $$

    는 임의의 $\lambda > 0$에서 언제나 존재하고 유일하다. 능형회귀가 원래 다중공선성(multicollinearity)을 다루려고 고안된 것도 이 때문이다(18장).

---

## 정리하며

**기울기가 $0$ 인 세 점 가운데 어디가 바닥인가?** $(1,\ 1)$ 과 $(-1,\ -1)$ 이다. 두 점에서는 행렬식 둘이 $12$ 와 $128$ 로 모두 양수라 어느 방향으로 움직여도 올라간다. $(0,\ 0)$ 에서는 둘째 행렬식이 $-16$ 이다. 내려가는 방향이 남아 있는 고개라는 뜻이다. 모든 방향을 다 가 보는 대신 수 둘의 부호로 판정이 끝났다.

양의 정부호성은 이차형식이 엄격히 양수임을 보장하는 행렬의 성질이며, 이는 가역성, 잘 정의된 밀도, 유일한 최소제곱해로 이어진다. 핵심적인 동치 특성화들 — 양의 고윳값, 양의 선행 주소행렬식, 촐레스키 분해의 존재 — 은 서로 다른 계산적·이론적 도구를 제공한다. 통계에서 $\boldsymbol{\Sigma}$의 양의 정부호성이 다변량 정규분포를 떠받치고, $\mathbf{X}^\top\mathbf{X}$의 양의 정부호성이 최소제곱추정량의 존재를 보장한다.
