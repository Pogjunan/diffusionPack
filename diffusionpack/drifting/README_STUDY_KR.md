# Drifting — 구현 학습 저장소

현재 기준: Step 1 기본 Drifting field와 MLP, Step 2 DiT Patch Embedding까지. 이전 완성형 코드는 `previous`, 수식과 pseudocode는 `pseudocode`, 단계별 실행 코드는 `implementation`에 분리한다.

## 폴더

- `previous/`: `Drifting_From_Zero_CIFAR32.zip`에 있던 기존 CIFAR-10 구현과 가이드, 예제, 테스트 및 과거 진단 기록. 패키지 위치 이동에 필요한 import, 직접 실행 경로만 수정했다. 이전 실험 checkpoint와 공식 저자의 소스 파일은 포함하지 않는다. 기존에 설치된 `diffusionpack/drifting/*.py`는 덮어쓰지 않는다.
- `pseudocode/`: 이해한 수식과 알고리즘을 Python 형태로 기록하며 실제 코드의 위치, 이전 구현 및 공식 구현과의 차이를 정리한다. 실행용이 아니다.
- `implementation/`: 앞으로 하나씩 검증하면서 쌓아갈 실제 PyTorch 코드. 아직 기본 toy와 DiT Patch Embedding뿐이다. 이전 전체 구현을 import하여 숨겨서 사용하지 않는다. 테스트에서만 이전 구현과 비교한다.

## 현재 단계

| 단계 | 상태 |
|---|---|
| MLP, Gaussian noise, checkerboard sampling | 구현 및 테스트 |
| Eq. (8)–(12) 기본 field, stop-gradient, MSE, Adam | 구현 및 테스트 |
| DiT patchify, linear embedding | 구현 및 테스트 |
| Positional embedding, attention, DiT 전체 | 다음 학습 단계; 미구현 |
| 양방향 kernel normalization, feature/drift normalization, CFG | 기존 보관본에만 있음; 차례로 검토할 예정 |
| MAE, ConvNeXt, memory bank, CIFAR 학습/FID | 기존 보관본에만 있음 |

## 설치와 실행

최신 `main`을 내려받은 뒤 저장소 루트에서 실행한다. 기존 루트 파일 삭제나 rename은 필요하지 않다. PyTorch가 설치된 환경에서 `matplotlib`, `pytest`가 필요하다. 기존 전체 모델을 실행할 때는 `previous/requirements-drifting.txt`도 참고한다.

저장소 루트에서:

```bash
python -m pip install -r diffusionpack/drifting/implementation/requirements.txt
python -m diffusionpack.drifting.implementation.toy --device cuda --steps 2000 --batch-size 2048 --output runs/drifting_study_step1_gpu
python -m diffusionpack.drifting.implementation.toy --device cpu --batch-size 256 --steps 500 --output runs/drifting_study_step1_cpu
python -m diffusionpack.drifting.implementation.patch_example
python -m pytest -q diffusionpack/drifting/implementation/tests
python -m pytest -q diffusionpack/drifting/previous/tests
```

Toy는 실행할 때 지정한 새 output 폴더에 metrics.json, samples.png, latest.pt를 저장한다. 기본 field만 사용한다. 기존 demo/image 비교는 previous/examples에서 가능하다. 이 구현은 아직 CIFAR 이미지를 생성할 수 있는 완성된 DiT가 아니다.

기존 CIFAR 코드는 다음 명령의 도움말을 참고한다.

```bash
python -m diffusionpack.drifting.previous.main --help
```

기존 run을 덮어쓰지 않도록 새 `--output` 및 `--mae-output`을 지정한다. 새 학습용 toy의 checkpoint를 기존 DiT checkpoint와 교환하지 않는다.

## 앞으로의 진행 방식

한 단계마다 논문 수식 → pseudocode → 실제 PyTorch 코드 → 기존 구현 및 저자 코드 대조 → 필요한 변경 및 테스트의 순서로 진행한다. `pseudocode`와 `implementation`의 현재 상태를 함께 갱신한다. `previous`의 알고리즘은 비교 기준으로 보존한다. 공식 코드는 [고정 commit 45ff033](https://github.com/lambertae/drifting/tree/45ff03309633a1dbce51c1a89a0291d255026bef) 링크로만 참조한다. 최종 채택할 구성은 학습 결과와 수식 검증을 토대로 결정한다.

## 기준과 제한

기존 모델 보관본은 2026-12-14에 생성한 `Drifting_From_Zero_CIFAR32.zip`, 단계별 구현은 `Drifting_Step1_Basic_Field_Patch.zip`과 `Drifting_Step2_DiT_PatchEmbedding.zip`에서 이어진다. GitHub의 기존 Drifting feature branch `95718f93f689c7f1daee78b970ff6139ecd912c3`와 서버의 실행 파일은 동일하다고 가정하지 않는다. 이 디렉터리는 단계별 구현을 위한 저장소 기준이다. `previous`는 보관하고, `pseudocode` 및 `implementation`을 함께 갱신한다. CPU 검증 범위는 `VERIFICATION.md`에 기록한다.
