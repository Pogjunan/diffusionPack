# Step 1. MLP + 기본 Drifting field + MSE

논문 §3.1–3.3, Eq. (1), (6), (8)–(12). 기본형의 학습용 구현이며 저자의 양방향 정규화까지 재현한 것은 아니다.

## 수식

- Noise: epsilon ~ N(0, I_32), epsilon: [N,32]
- Backbone: MLP, Linear(32,256) → SiLU → Linear(256,256) → SiLU → Linear(256,256) → SiLU → Linear(256,2)
- 생성: x = f_theta(epsilon), x: [N,2]
- 실제 표본: positive = sample_real(M), [M,2]. checkerboard 분포.
- Negative: 같은 batch에서 만든 x, 자기 자신 제외.
- k(x,y) = exp(-||x-y||_2 / tau), tau = 0.05.
- A_pos, A_neg: 각 표본 집합의 행별 정규화 가중치.
- V_pos = A_pos @ positive - x; V_neg = A_neg @ x - x; V = V_pos - V_neg.
- target = stopgrad(x+V); L = mean((x-target)^2).
- theta를 optimizer로 갱신한다. 추론은 noise → MLP 한 번이다.

## Pseudocode

```python
backbone = MLP(32, 256, 2)
optimizer = Adam(backbone.parameters(), lr=0.001)

for step in range(steps):
    positive = sample_real(N)
    epsilon = randn(N, 32)
    x = backbone(epsilon)

    with no_grad():
        logits_pos = -cdist(x, positive) / tau
        logits_neg = -cdist(x, x) / tau
        logits_neg.fill_diagonal_(-inf)
        A_pos = softmax(logits_pos, dim=1)
        A_neg = softmax(logits_neg, dim=1)
        V_pos = A_pos @ positive - x
        V_neg = A_neg @ x - x
        V = V_pos - V_neg
        target = x + V

    loss = MSE(x, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with no_grad():
    samples = backbone(randn(N_new, 32))
```

## 현재 실행 코드와 대응

| 연산 | 파일 및 줄 |
|---|---|
| MLP | `implementation/backbone.py` 4–12 |
| Real sampling | `implementation/toy.py` 12–16 |
| Basic field | `implementation/loss.py` 5–13 |
| Detached target, MSE | `implementation/loss.py` 16–20 |
| Backbone·optimizer 생성 | `implementation/toy.py` 51–52 |
| Sampling·학습 | `implementation/toy.py` 71–78 |
| 고정 noise 평가 | `implementation/toy.py` 64 |

## 기존 코드 및 저자와 비교

- `previous/examples/drifting_toy.py`: `demo_loss` 21–33, 이미 결합 kernel 행·열 정규화를 사용한다.
- `previous/loss.py`: `drifting_loss` 10–83, 이미지용 scale, affinity floor, temperature별 RMS 정규화와 CFG reference 가중치까지 포함한다.
- 저자 [drift_loss.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/drift_loss.py#L68-L133), Appendix A.1 Algorithm 2와 A.6. 저자의 코드는 repository에 복제하지 않는다.
- 기본식은 이해를 위한 시작점이다. 이후 어떤 field를 최종 채택할지는 각각을 이해하고 비교 실험한 뒤 정한다.
- 500-step CPU checkerboard 결과가 이전에 충분하지 않았다는 사실은 보존한다. 기본식의 대규모 이미지 생성 성능은 확인되지 않았다.
