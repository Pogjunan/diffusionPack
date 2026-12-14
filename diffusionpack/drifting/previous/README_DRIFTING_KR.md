> 보관본 안내: 아래 원래 가이드의 경로는 통합 전 기준이다. 현재 실행은 저장소 루트에서 `python -m diffusionpack.drifting.previous.main --action ...`을 사용한다. 보관본 테스트는 `python -m pytest -q diffusionpack/drifting/previous/tests`로 실행한다. 기존 실험 경로와 충돌하지 않도록 `--output`, `--mae-output`을 별도로 지정한다.

# Drifting Models: From Zero — CIFAR-10 재현 및 학습 가이드

이 패키지는 기존 diffusionPack의 Drifting 폴더를 대체할 수 있는 독립 실행용 PyTorch 코드다. 저자의 ImageNet-256 성능을 그대로 재현했다는 뜻은 아니다. CIFAR-10 32×32에서 동일한 핵심 학습 원리를 검증하기 위한 축소 baseline이다. 기존 diffusionPack을 덮어쓰지 말고 별도 디렉터리에 압축을 푼다. 기존 v2/v3 generator를 새 학습 설정으로 이어서 학습하지 않는다.


## 이번 학습용 구조 개편

기준은 `Drifting_PyTorch_Reproduction_CIFAR32.zip`이다. 서버에서 별도로 수정한 파일을 받지 않았으므로 서버 로컬 코드와 일치한다고 가정하지 않는다. 진행 중인 학습 프로세스는 수정하지 말고, 새 작업 디렉터리에서 아래 구조를 읽는다.

- `loss.py`: 기존 `drifting_loss()`에 `image_loss()`와 MAE 구현을 통합했다. 사용되지 않던 `ResNetMAE.features()`는 제거했다. `ConvGNReLU`는 동일한 `nn.Sequential`을 반환하는 `conv_gn_relu()`로 단순화했다. CFG negative weight의 반복 계산도 줄였다.
- `main.py`: `runner.py`를 통합했다. CLI 인자와 기본 경로, 학습 단계, optimizer, EMA 및 checkpoint 저장은 유지한다.
- `evaluate.py`: 학습과 생성에서 공통으로 사용하는 checkpoint 로딩 및 SHA-256 계산을 둔다. 생성·평가 동작은 유지한다.
- `config.py`, `data.py`, `dit.py`, `features.py`, `examples/drifting_toy.py`는 이전 ZIP과 동일하다. `tests/test_drifting_author.py`는 새 import 구조에 맞췄다.
- `mae.py`, `runner.py`는 새 구조에서 사용하지 않는다. 파일 수를 줄인 것이며, 기존 기능을 대거 삭제하거나 줄 수를 억지로 절반으로 압축하지 않았다. 빈 `__init__.py`와 example/test를 제외한 본체는 9개에서 7개 파일로 줄었다. 전체 Python 줄 수 1,513 → 1,502, def 수 60 → 59(메서드·nested 함수·test 포함)이다.

기존 v4 checkpoint는 state_dict로 저장하므로 이동한 Python class 이름에 의존하지 않는다. 단, 구조·데이터·signature가 동일해야 한다. 실제 CPU 회귀 검증에서는 기존 ZIP의 MAE 2-step checkpoint와 새 코드의 결과가 일치했고, 기존 ZIP에서 generator 2-step까지 학습한 후 새 코드에서 4-step까지 이어 학습한 결과가 기존 ZIP의 4-step 연속 학습과 정확히 같았다. 모델, EMA, optimizer, CPU RNG 및 reference bank 상태를 비교했다. 기존 pytest 9개도 모두 통과했다. 실제 ConvNeXt 가중치/CUDA/FID는 새 구조에서 실행하지 않았다.

## 논문에서 출발하는 구현 학습 순서

논문 v3의 p.3–5, Eq. (1), (6), (8)–(12), Algorithm 1에서 시작한다. 처음부터 모든 구현을 외우거나 완성된 코드를 읽는 것이 아니라, 필요한 개념이 등장할 때마다 구현을 쌓는다.

| 단계 | 구현할 내용 | 대응 코드 |
|---|---|---|
| 1 | 실제 분포에서 샘플링하고 noise를 generator로 변환 | `examples/drifting_toy.py`: `sample_real()`, MLP 생성 |
| 2 | pairwise distance, kernel, positive/negative field, stop-gradient | `examples/drifting_toy.py`: `demo_loss()`; 논문 Algorithm 2와 대응 |
| 3 | optimizer step과 생성 분포 평가 | `examples/drifting_toy.py`: `main()`, `compare()` |
| 4 | 이미지용 정규화와 CFG negative weight 확장 | `loss.py`: `drifting_loss()`; 논문 A.1, A.6, §3.5 |
| 5 | 이미지 generator: patch, embedding, attention, condition, output | `dit.py`: `RMSNorm`, `DiTBlock`, `DriftingDiT` |
| 6 | 이미지 feature 공간 및 MAE | `loss.py`: `ResNetMAE` 등, `features.py`: `FeatureModel`, `ConvNeXtFeatures`, `feature_groups()`, `loss.py`: `image_loss()` |
| 7 | 실제 데이터, reference bank, 통합 학습 | `data.py`, `config.py`, `main.py` |
| 8 | one-step 생성 및 FID, 수식/코드 검증 | `evaluate.py`, `tests/test_drifting_author.py` |

논문의 원리 설명에 쓰이는 Eq. (8)–(10)의 개별 분포 정규화와 Algorithm 2의 joint/bidirectional 정규화, 그리고 이미지용 실제 코드의 추가 scale/floor/RMS 정규화는 구분한다. Toy demo와 production loss는 일부 연산이 다르다. 학습 중인 전체 run을 바꾸지 않고 각 연산을 이해한 다음 별도의 실험으로 검증한다.

## 1. 비교 기준

- 논문: https://arxiv.org/abs/2602.04770v3
- 저자 ImageNet JAX 코드: https://github.com/lambertae/drifting/tree/45ff03309633a1dbce51c1a89a0291d255026bef
- 저자 PyTorch 2D demo: https://github.com/lambertae/lambertae.github.io/blob/3f11f40ead05b0e424dac64f89e573e8d69f0668/projects/drifting/notebooks/drifting_model_demo.ipynb
- diffusionPack 출발점: https://github.com/Pogjunan/diffusionPack/tree/95718f93f689c7f1daee78b970ff6139ecd912c3 및 이전 Author-Aligned ZIP.

이번에는 ConvNeXt 학습 전처리의 clipping을 제거했다. 원본 ImageNet train.py는 has_clip=False로 feature extractor 입력을 만든다. 이미지 저장과 FID에서는 [-1,1]을 [0,1]로 변환하고 clip한다. Loss 자체, DiT, MAE의 연산은 기존 구현을 유지했다. 학습 전 MAE 검증을 추가했고 checkpoint에는 데이터 해시, MAE 해시, ConvNeXt의 가중치 해시와 학습 설정, memory bank 및 RNG 상태를 기록한다. generator checkpoint 형식은 이전 ZIP과 같은 v4다.

## 2. 실행 환경

L40S 서버의 CUDA용 PyTorch 및 torchvision이 이미 설치된 가상환경을 사용한다. CPU용 torch를 다시 설치하지 않는다. 새 디렉터리에서 ZIP을 풀고 아래를 실행한다. Python 3.10 이상을 권장하며 기존 서버 버전은 유지한다.

```bash
python -m pip install -r requirements-drifting.txt
python -c "import torch,torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pytest -q tests/test_drifting_author.py
```

ConvNeXt 가중치는 Hugging Face의 facebook/convnextv2-base-22k-224에서 받는다. 접근 가능한 캐시나 네트워크가 필요하다. 특정 revision을 지정할 경우 모든 train 명령에 동일한 `--convnext-revision`을 전달한다. MAE pretrain에서는 ConvNeXt를 사용하지 않는다. FID는 clean-fid와 평가용 Inception 가중치가 필요하다.

## 3. 먼저 2D 분포를 검증한다

공식 프로젝트의 toy는 실제로 PyTorch다. toy demo의 kernel은 거리의 exp를 행·열 합의 기하평균으로 나누며, 단일 온도 0.05를 사용한다. ImageNet용 loss.py는 거리 scale, 입력 scale, affinity floor, 여러 온도 및 field RMS 정규화가 추가된다. 두 방법을 같은 MLP와 같은 seed, 같은 checkerboard 데이터로 비교할 수 있다. 이 코드는 공식 toy의 연산을 간결하게 구현한 진단용이며 이미지 학습에는 사용하지 않는다.

```bash
python examples/drifting_toy.py --field demo --steps 2000 --batch-size 2048 --hidden-size 256 --device cuda --output runs/toy_demo
python examples/drifting_toy.py --field image --steps 2000 --batch-size 2048 --hidden-size 256 --device cuda --output runs/toy_image
```

CPU에서는 `--batch-size 256 --hidden-size 128 --device cpu`로 두 조건을 동일하게 줄일 수 있다. 두 출력 디렉터리는 새로 만들어야 한다. 결과는 metrics.json, samples.png, latest.pt로 기록된다. 같은 평가 noise를 모든 step에서 사용하며, 학습 noise와 positive 표본은 계속 새로 뽑는다. Sliced Wasserstein-1은 64개 방향으로 투영한 표본을 정렬해 절댓값 차이를 평균한 진단 지표다. 낮을수록 좋다. Checkerboard cell 비율만으로는 붕괴 여부를 판단할 수 없다.

이번 CPU 축소 실험(seed 42, batch 256, hidden 128)에서 demo의 SW1은 step 0/100/2000에서 0.48060/0.06607/0.03391, RMS는 step 2000에서 0.56128이었다. image loss는 step 100에서 SW1 0.48391, RMS 0.00807이었고, 더 긴 실행의 step 1000에서도 SW1 0.48636, RMS 0.00894였다. 후자는 도구 실행 제한으로 중단되어 2000 step 완료 결과가 아니다. 실제 checkerboard 표본 간 SW1은 약 0.01288, RMS는 약 0.57855였다. toy에서 나타난 차이는 원인을 좁히는 단서이지, 모든 설정에서 image loss가 실패한다는 증명은 아니다. diagnostics 폴더에 실제 기록을 보존했다. 별도의 GMM 탐색(seed 42, 8개 mode 반경 2, 표준편차 0.1, z 차원 2, hidden 128, AdamW, clip 2, batch 256, 2000 step)도 붕괴를 보였으며 해당 JSON은 참고용이다.

## 4. CIFAR-10 실행 순서

데이터는 압축 해제한 작업 디렉터리 아래 data/에 torchvision으로 다운로드된다. 32×32 train 50,000장과 test 10,000장. 기존 서버의 CIFAR-10 root를 쓰려면 각 단계에 `--data-root /절대경로`를 동일하게 지정한다. 원본 데이터 및 결과는 수정하지 않는다.

```bash
cd diffusionpack/drifting
python main.py --action check --device cuda --use-convnext
```

이 검사는 작은 합성 batch에 대해 feature extraction, loss, backward를 실행한다. 실제 ConvNeXt 가중치 로딩 확인에 유용하지만 기본 전체 batch가 GPU에 들어가는 것을 보장하지는 않는다.

```bash
python main.py --action pretrain --device cuda
python main.py --action mae-check --device cuda --mae-validation-count 1000
```

기본 MAE는 20,000 updates, batch 64, width 64, blocks (3,4,6,3), mask 2×2, ratio 0.5다. 마지막 2,000회에는 classification objective도 섞는다. validation.json에 EMA checkpoint 기준 masked RGB MSE, zero-fill MSE, unmasked classifier accuracy를 기록한다. 복원 및 분류 검사는 생성에 좋은 특징인지 판단하는 충분조건은 아니다. 기존 MAE를 재사용하려면 동일 구조·데이터·형식이어야 한다. 확인되지 않은 체크포인트를 섞지 않는다.

```bash
python main.py --action train --device cuda --train-steps 10
python main.py --action inference --device cuda --no-use-ema
```

새 generator의 첫 10회는 메모리 및 실제 batch 검사다. Warmup이 3,000회이므로 이 시점의 이미지 품질을 평가할 수는 없다. 정상적으로 실행되면 동일 설정에서 총 update 수만 늘린다.

```bash
python main.py --action train --device cuda --train-steps 1000
python main.py --action inference --device cuda --no-use-ema
python main.py --action inference --device cuda --use-ema
python main.py --action train --device cuda --train-steps 5000
python main.py --action inference --device cuda --no-use-ema
python main.py --action inference --device cuda --use-ema
python main.py --action fid --device cuda --fid-samples 5000 --no-use-ema
python main.py --action fid --device cuda --fid-samples 5000 --use-ema
```

여기서 `train-steps`는 추가 횟수가 아니라 총 optimizer update 수다. 기존 latest.pt에서 재개한다. 같은 run에서는 class_groups, sampling, feature encoder, precision 및 warmup 등 설정을 바꾸지 않는다. 메모리가 부족하면 먼저 `--feature-batch-size 4` 또는 `8`을 적용하되 새로운 출력 폴더로 시작한다. class_groups 변경은 정규화와 batch 크기도 바뀌는 별도 실험이다. MAE fine-tuning 시작점은 전체 mae_steps에 의존하므로 MAE의 총 학습 횟수를 바꿔서 재개하지 않는다.

생성 품질 및 raw 출력이 안정적이고 다양성도 확인되면 10,000 → 30,000까지 같은 방식으로 진행한다. FID는 5,000장 진단 후 충분한 생성 품질이 있을 때 50,000장 평가한다. 같은 checkpoint에서 CFG=1.0을 우선 비교하고 CFG=1.5,2.0은 별도 표기한다.

```bash
python main.py --action fid --device cuda --fid-samples 50000 --no-use-ema
python main.py --action fid --device cuda --fid-samples 50000 --use-ema
```

기본 경로는 저장소 루트의 runs/drifting_cifar32_repro, runs/drifting_cifar32_mae_repro다. metrics.jsonl, summary.json, validation.json, inference_raw.json, inference_ema.json, fid_raw.json, fid_ema.json 및 각 평가별 preview PNG를 확인한다. FID용 PNG 디렉터리에 preview는 포함되지 않는다. 각 run의 최신 checkpoint는 덮어쓰므로 중요한 중간 checkpoint는 별도 보존한다. 16×16으로 실험하면 `--resolution 16`을 각 단계에 전달하며 별도 출력 경로를 사용한다. 16×16 FID는 같은 크기로 축소한 참조와 평가해야 하며 원본 32×32 FID와 직접 비교하지 않는다.

## 5. DiT: 생성기 한 번의 forward

기존 DDPM의 denoiser는 x_t와 t를 받아 noise 등의 target을 예측한다. 이 구현에서 DiT는 denoiser가 아니다. Gaussian noise z, class c, 32개의 무작위 style index s, CFG 값 a를 받아 완성된 RGB 이미지를 한 번 출력한다. 시간 변수 t는 없다.

기본 32×32 설정에서 한 표본의 shape는 다음과 같다. batch 축 B는 유지한다.

| 단계 | Shape | 연산 |
|---|---|---|
| Gaussian noise | B,3,32,32 | 표준정규분포에서 sampling |
| Patchify | B,256,12 | 2×2 RGB patch 하나를 12개 좌표로 펼침 |
| Linear patch embedding | B,256,384 | 공유 Linear(12,384) |
| Position embedding | B,256,384 | 초기 2D sin/cos 위치표현을 더함, 학습 가능 |
| Class/style/CFG embedding | B,384 | class embedding + 32개 style embedding 합 + 0.02×RMSNorm(CFG embedding) |
| Register token 추가 | B,272,384 | 16개 register, 공간 patch 256개 |
| DiT block ×6 | B,272,384 | 조건부 AdaLN형 modulation, QK-normalized attention, RoPE, SwiGLU |
| Final head | B,256,12 | register 제거, 공유 선형층으로 patch 값 예측 |
| Unpatchify | B,3,32,32 | 원래 위치에 patch 값을 배치 |

Attention에서 Q,K,V는 각각 6개 head, head당 64차원이다. Q와 K를 RMSNorm과 1D RoPE로 변환한 후 softmax(QKᵀ/√64)V를 계산한다. MLP는 SiLU(W_g h) ⊙ W_v h를 W_o로 다시 변환한다. 조건 벡터에서 만든 shift, scale, gate가 residual branch를 조절한다. 마지막 선형층 및 modulation은 저자처럼 zero initialization을 사용한다. 따라서 초기에는 출력이 0이고, 첫 backward에서는 출력층이 먼저 학습된다. 학습이 진행되면 내부 block의 parameter에도 gradient가 전달된다. 이 구조는 diffusionpack/drifting/dit.py의 DriftingDiT.forward 및 DiTBlock.forward에서 확인한다. 기본 DiT parameter는 17,563,404개다.

## 6. 실제 학습에서 loss에 들어가는 데이터

한 update의 기본값은 2개 class group이다. 각 group은 생성 64장, 실제 positive 128장, unconditional real negative 32장을 사용한다. 두 group의 class label이 같을 수도 있다. Generator의 출력은 [128,3,32,32]다. Reference bank에는 최근 관측한 실제 사진의 index와 flip이 저장되며 generator의 과거 출력은 저장하지 않는다. Generated negative는 현재 batch의 다른 생성 이미지다. CFG 학습에 추가하는 unconditional negative는 전체 실제 데이터 bank에서 뽑는다.

동결된 MAE와 ConvNeXt에 실제 및 생성 이미지를 통과시킨다. 각 feature가 [B,T,D]라면 class와 location을 유지하도록 [G,T,N,D]를 [G×T,N,D]로 바꾼다. 예를 들어 MAE stem의 위치가 32×32이고 feature dim이 64라면 생성 특징은 [2048,64,64]이다. 여기서 첫 축은 class group×위치다. 모든 위치에서 샘플 간 비교를 하지만 위치 간 결합분포의 학습이 자동 보장되는 것은 아니다. 전체 이미지 벡터 global, 입력 norm_x, global/local mean/std, 중간 block feature도 별도로 사용한다. ConvNeXt에는 224×224로 bilinear resize한 RGB가 입력된다. MAE와 ConvNeXt를 고정하더라도 생성 이미지에 대한 미분은 유지한다.

`loss.py`에서는 generated G×N×D, reference G×(N+M+K)×D에 대해 L2 distance → 전체 거리 scale → self-distance mask → 양방향 softmax → weighted attraction/repulsion → 온도별 field RMS 정규화 → detached target을 계산한다. 마지막 MSE에서 gradient는 현재 prediction 경로로만 돌아간다. 합산된 모든 feature loss를 backward하고 AdamW 및 EMA를 갱신한다. inference에서는 DiT만 사용하므로 NFE=1이다. 생성 시 style 및 noise seed를 함께 고정해야 결과를 재현할 수 있다.

## 7. 검증 상태와 제한

- PyTorch 2.10.0+cpu에서 테스트 9개 통과. 합성 이미지로 MAE 학습/검증, generator 학습/저장/정확한 재개, one-step PNG 생성을 점검했다.
- 32×32 기본 MAE-only synthetic forward/backward는 86개 feature 항, DiT 17,563,404개 및 MAE 26,856,717개 parameter로 통과했다.
- ConvNeXt의 실제 pretrained weight를 다운받을 수 없는 환경이어서 모의 backbone으로 feature 구성, chunking, out-of-range 입력에서 clipping하지 않는 gradient를 검증했다. 실제 ConvNeXt CUDA 연산 및 공식 JAX 출력과의 새 비교는 아직 미실행이다.
- 2D demo 결과는 직접 측정했다. 이미지용 loss와 같은 작은 MLP를 결합한 실험은 붕괴를 보였다. 원인을 하나로 확정하지 않았으며 production loss는 임의 변경하지 않았다.
- 실제 CIFAR-10 데이터, L40S 장시간 학습, 실측 FID는 이번 환경에서 실행하지 않았다. `python main.py --device cuda`로 한꺼번에 실행할 수도 있지만, 이번에는 단계별 검증을 우선한다.
- 공식 Pixel B/16은 256×256 ImageNet, hidden 768, 12 blocks, 128 groups, 100,000 updates, ImageNet 사전학습 MAE 및 ConvNeXt를 사용한다. 우리의 작은 MAE, batch, warmup, precision 및 데이터는 다르다. 논문 성능의 동일 재현을 보장하지 않는다.
- 이전 Codex 로컬 코드 전체는 접근하지 못했으므로 이 패키지는 해당 코드가 아닌 마지막 PyTorch Reproduction ZIP을 기준으로 한다. 기존 GitHub에는 변경하지 않았다.
