# Prediction D: 문제와 변경 결과

## 무엇을 바꿨나

**변경 위치는 U-Net의 출력으로 epsilon 예측값을 만드는 부분입니다.**
기존 C는 epsilon을 직접 출력했습니다. D는 v를 출력하고 아래 변환을 거쳐
실제로 주입한 Gaussian epsilon과 일반 MSE를 계산합니다.

```python
a = alpha_bar.sqrt()
s = (1 - alpha_bar).sqrt()
eps_pred = s * noisy_future + a * v_pred
loss = (eps_pred - injected_noise).square().mean()
```

같은 변환을 sampling에도 적용합니다. 기존 epsilon checkpoint를 변환한 것이 아니라,
이 출력 구성을 사용해 학습한 모델입니다. 정확한 명칭은
**v-parameterization을 사용하는 epsilon-MSE 학습**입니다.
수학적으로 v 기준에서는 `alpha_bar * (v_pred - v_target)^2`에 해당합니다.

## 이전 문제와 개선

이번 설정에서 직접 epsilon을 학습한 모델은 고노이즈에서 미래 지도의 평균값을
충분히 정확하게 추정하지 못했습니다. 이 오차가 생성 후반에도 남아 최종 오차의
큰 부분을 차지했습니다. D는 입력의 큰 noise 성분을 수식으로 직접 전달하고,
U-Net 출력으로 나머지를 표현하도록 바꿨습니다. 이에 따라 출력 스케일과
gradient 경로도 달라집니다.

| 모델 | 생성 MSE | 지도별 평균값 오차 제곱의 평균 |
| --- | ---: | ---: |
| C: 직접 epsilon + 일반 epsilon-MSE | 0.346849 | 0.288674 |
| D: v를 epsilon으로 변환 + 일반 epsilon-MSE | 0.067531 | 0.003653 |
| A: v + sigma squared 가중 loss | 0.054220 | 0.000425 |

Persistence MSE는 0.074402입니다. D는 C보다 생성 MSE가 80.5% 낮고,
지도 평균값 오차는 98.7% 감소했습니다. 공간 패턴 MSE는
0.058176에서 0.063877로 소폭 증가했으므로, 주된 개선은 전체 값 수준입니다.

평가: 실제 SSI 512×512, 과거 5장으로 30분 뒤 1장 예측, epoch 10,
validation 30개 × 3회, 일반 가중치, DDIM-40 eta=0.
고정 [0, 26.347150802612]을 [-1, 1]로 변환했고 평가 clipping은 없습니다.
생성 MSE는 각 생성물을 GT와 비교한 뒤 평균한 값이며 Test 결과가 아닙니다.
출처: 사용자가 제공한 `d_report.zip`의 `D_REPORT.txt`와 `D_results.csv`.

## 왜 바로 판단하지 못했나

직접 epsilon 출력과 일반 epsilon-MSE는 유효한 표준 구성입니다.
따라서 이 구성이 있다는 사실만으로 코드 오류라고 판단할 수는 없었습니다.
초기에는 출력 방식과 loss 가중치를 함께 바꿨고, 작은 epsilon-loss가
좋은 미래 지도 생성을 뜻하는 것처럼 읽혔습니다. Train/validation, 일반/EMA,
GT-noised 진단/실제 생성 지표의 혼재도 판단을 늦췄습니다.

그렇지만 성공한 v 코드가 있었으므로, 동일 코드에서 A-D-C 비교를 더 일찍
했어야 했습니다. LR과 GN 등을 반복 검사하기 전에 출력 구성과 loss를
분리했으면 원인 범위를 더 빨리 좁힐 수 있었습니다.

## 현재 결론과 코드

**일반 epsilon-MSE를 유지하면서 출력 매개화를 바꾸자, 주된 평균값 오차가
크게 줄고 persistence보다 낮은 생성 MSE를 얻었습니다.** 특정 GN/Conv의
연산 오류나 epsilon 방식 전체의 한계가 확인된 것은 아닙니다.
A가 더 낮은 오차를 보였고 D의 EMA MSE는 0.090996입니다.
A/C의 역산 epsilon target과 D의 직접 주입 noise target에는 FP32 차이가
있습니다. 기록된 target 차이 MSE는 약 `3.27e-14`부터 `4.31e-14`로 작으며,
이 차이가 큰 생성 성능 격차를 설명한다는 근거는 없습니다.

GitHub 구현 위치는 `diffusionpack/prediction.py`의 `prediction_epsilon`입니다.
`run_prediction_d.py`는 D 학습 및 DDIM-40 추론을 선택합니다.
checkpoint에 출력 의미를 저장하고, 추론과 이어 학습에서도 이를 확인합니다.
수식, gradient, sampler, checkpoint 및 기존 경로를 포함한 CPU 테스트 177개를
통과했습니다. GitHub의 gamma/AdaGN backbone에 D 방식을 이식했으며,
위 성능 수치는 defaultcode2 D 실험에서 얻은 값입니다.

## 배경 문헌

- Salimans and Ho, [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/pdf/2202.00512), section 4: v 표현과 낮은 SNR에서 epsilon 출력 오차의 확대.
- Karras et al., [Elucidating the Design Space of Diffusion-Based Generative Models](https://proceedings.nips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf), section 5: 입력 skip과 출력 스케일을 이용한 preconditioning. D를 이 관점으로 해석할 수 있으나 전체 EDM 구현과 동일한 것은 아닙니다.
