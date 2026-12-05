# Prediction D

기준: GitHub `Pogjunan/diffusionPack` main, `6fe87598475d2dc8b529214948fddacaa4c5ec7c`.

## 이번에 옮긴 것

**U-Net의 원시 출력은 v, 학습 loss는 일반 epsilon-MSE**입니다.
직접 epsilon을 출력하는 기존 방식도 유지합니다.

조건은 과거 지도, 생성 대상은 미래 지도입니다. 입력과 미래 여러 장을
각각 채널 축에 결합하는 기존 방식, gamma conditioning, AdaGN을 유지합니다.

학습에서 `gamma`는 인접한 `alpha_bars` 사이의 linear interpolation으로
샘플링합니다. 같은 gamma를 미래 지도 noising, U-Net conditioning,
v-to-epsilon 변환에 사용합니다.

```python
alpha = gamma.sqrt()             # sqrt(alpha_bar), not one-step alpha
sigma = (1 - gamma).sqrt()        # forward noise coefficient, not reverse sigma
noisy = alpha * future + sigma * noise
v_pred = model(noisy, gamma_for_embedding, history)
eps_pred = sigma * noisy + alpha * v_pred
loss = (eps_pred - noise).square().mean()
```

실제 구현에서는 gamma를 `[B, 1, 1, 1]`로 broadcast합니다.
미래 지도와 U-Net 출력 shape는 `[B, future_steps * map_channels, H, W]`입니다.
MSE의 정답은 실제 주입한 Gaussian noise이며, 역산해서 만든 noise가 아닙니다.
추가 loss weighting, 평균 교체, residual target, Min-SNR을 넣지 않았습니다.

생성에서는 각 정수 timestep의 `gamma = alpha_bars[t]`로 epsilon을 계산하고
기존 DDPM/DDIM sampler에 전달합니다. 미래 GT는 생성 함수에 전달하지 않습니다.
변환과 D sampler의 상태는 최소 FP32를 유지합니다. U-Net은 기존 AMP 설정을
사용할 수 있습니다. 명시적인 FP64 수치 검사는 FP64를 유지합니다.

## 실행

`run_prediction.py`의 기존 `train_config`, `inference_config`, validation/test
CSV 경로를 실제 데이터에 맞춥니다. D launcher는 이 값을 그대로 가져오고
출력 방식, 저장 폴더, DDIM-40 추론 옵션만 설정합니다.

예를 들어 실제 SSI 5장으로 30분 뒤 1장을 예측한다면 다음 항목을 설정합니다.
나머지 U-Net 크기, batch, LR, warmup, 학습량은 사용하려는 기존 설정을 유지합니다.

```python
train_config = PredictionTrainConfig(
    csv_path="data/ssi/train.csv",
    resolution=512, history_steps=5, future_steps=1, map_channels=1,
    cadence_minutes=30, lead_minutes=30,
    value_min=0.0, value_max=26.347150802612,
    units="stored SSI array units; physical conversion unverified",
    backbone="ddpm",
    # Set the batch size, model width, epochs, LR and warmup for your environment.
)
valid_csv = "data/ssi/valid.csv"
test_csv = "data/ssi/test.csv"
inference_config = PredictionInferenceConfig(
    csv_path=valid_csv, max_origins=30, samples=3,
)
```

CSV와 NPY의 형식은 기존 README의 prediction 예시와 같습니다. 기존
`defaultcode2`의 train/valid/test TXT 목록을 이 CSV로 자동 변환하지 않습니다.
이미 검증된 분할과 시점 목록을 보존해야 합니다.

```bash
python run_prediction_d.py check
python run_prediction_d.py train
python run_prediction_d.py inference --weights model
python run_prediction_d.py inference --weights ema
```

새 checkpoint는 `runs/prediction_d/latest.pt`에 저장됩니다.
다른 폴더는 각 명령에 `--output runs/my_d`를 동일하게 지정합니다.
이어 학습은 D 설정과 학습 목표를 유지하고 학습 종료 지점을 늘린 뒤
`python run_prediction_d.py train --resume`으로 실행합니다.

기존 `run.py` / `run_prediction.py`를 그대로 쓰는 경우에는
`PredictionTrainConfig(output_parameterization="v", output="runs/prediction_d", ...)`
만 지정하면 됩니다. 추론은 checkpoint의 출력 방식을 읽으므로 별도의
v/epsilon 선택이 필요 없습니다. `weights="model"` 또는 `"ema"`로 고릅니다.

**데이터 확인, 학습, 추론은 별도 실행입니다.** 현재 GitHub의 학습 루프는
validation 생성 MSE를 자동 계산하지 않습니다. `inference`는 저장된 가중치로
예측 NPY를 생성하며, 정확한 기존 30개 사례/seed 비교는 별도 평가 설정이 필요합니다.
`max_origins=30`은 CSV에서 사용 가능한 마지막 30개를 선택합니다.
추론 seed는 기본 123이며 `--seed`로 바꿀 수 있습니다. 같은 설정으로
일반/EMA를 각각 실행하면 같은 초기 noise 순서를 사용합니다. 기존 실험의
세 sampling seed별 평가 목록은 별도로 지정해야 합니다.

## 숫자의 의미

- 학습 로그의 `loss`: Gaussian epsilon 예측 MSE. 미래 지도 생성 MSE가 아닙니다.
- `prediction_sample`: 정규화 좌표계의 미래 지도. 중간/최종 clipping 없음.
- `infer_prediction`이 저장하는 NPY: 기존 `inverse_scale`을 거친 원본 수치 좌표계.
- SSI 원본 NPY가 `[0, 26.347150802612]`이고 동일 bounds를 쓸 때
  정규화는 `x = 2 * raw / 26.347150802612 - 1`입니다.
- 저장 NPY에서 기존 `[-1,1]` 생성 MSE를 계산하려면 prediction/GT 모두 같은
  변환을 적용합니다. MSE 계산 전에 clipping하거나 영상별 min-max를 쓰지 않습니다.
- 샘플별 MSE 평균과 여러 생성물을 먼저 평균한 영상의 MSE는 별도로 보고합니다.

## 호환성 및 실험 범위

`model_config.output_parameterization`과 `training.loss_objective`를 저장하고
추론/재개에서 검사합니다. 구형 metadata 없는 prediction checkpoint는 기존
직접 epsilon 모델로 읽습니다. v/epsilon 가중치 shape가 같아도 의미는 다릅니다.
기존 epsilon checkpoint를 D로 바꿔 읽거나 재개하는 것은 거부합니다.

보고된 D의 생성 MSE 0.067531은 사용자가 수행한 **defaultcode2 실험**의 결과입니다.
실제 SSI +30분, validation 30개 x 3회, 일반 가중치, DDIM-40, `[-1,1]`,
clipping 없는 평가입니다. 이번 GitHub 이식본을 학습해서 얻은 수치가 아닙니다.

| 항목 | 보고된 defaultcode2 D 실험 | 이번 GitHub 이식 |
| --- | --- | --- |
| 출력/목적함수 | v를 epsilon으로 변환 / 일반 epsilon-MSE | 동일한 방식 |
| Backbone | defaultcode2 U-Net | 기존 PredictionUNet |
| Noise conditioning | 정수 timestep | 연속 gamma + AdaGN |
| 학습 noise level | DDIM에 정렬된 40개 index | 1,000개 구간에서 gamma interpolation |
| Optimizer/EMA/학습 일정 | D 실행 설정 | 기존 diffusionPack 설정 |

따라서 기존 D checkpoint를 이 U-Net에 직접 로드하지 않습니다.
이식본의 실제 SSI 성능, 장기 GPU 학습, Test/FID는 아직 측정하지 않았습니다.
Restoration, unconditional, SCRD의 구현은 이번 수정 대상이 아닙니다.

실험에서 무엇이 개선됐는지는 [짧은 결과 보고서](PREDICTION_D_RESULT.md)에 정리했습니다.

## 검증

`tests/test_prediction_d.py`에서 수식/gradient, 학습 noise·gamma 일치,
FP32 변환, 여러 미래 채널, DDPM/DDIM oracle, DDIM-40 직접 v 수식 비교,
체크포인트 저장·재개·raw/EMA 추론, 기존 epsilon 하위 호환을 검사합니다.
합성 데이터의 짧은 CPU 실행은 SSI 성능 검증과 구분합니다.

```bash
python -m pytest -q tests/test_prediction_d.py
```

직접 v로 계산한 clean estimate와 epsilon 변환 후 계산한 값은 수학적으로
같지만 FP32 반올림 오차가 있습니다. 이번 수치 검사에서는 t=999의 최대
차이가 약 `2.03e-5`였고, DDIM-40 최종 값도 직접 v 식과 검사 허용 오차
`atol=rtol=3e-5` 안에서 일치했습니다. 공통 sampler 공식은 변경하지 않았습니다.
