# 검증 기록

CPU, PyTorch 2.10.0+cpu. CUDA 없음.

- `previous`의 Python 소스는 From Zero ZIP에서 import 경로와 직접 실행 경로만 수정한 것과 정확히 일치한다.
- Python 파일 전체에서 주석과 docstring이 없음을 검사했다.
- 보관본 9개 + 단계별 구현 9개 = 18 tests passed (3.37 s).
- 기존 checkpoint의 resume 검사는 보관본의 소규모 합성 이미지 test로 실행했다. 실제 과거 L40S checkpoint를 불러온 것은 아니다.
- `python -m diffusionpack.drifting.previous.main --help` 정상.
- Patch example: noise (2,3,32,32), patches (2,256,12), W (384,12), tokens (2,256,384), gradient norm 0.0256952476.
- 기존 Step 2 basic toy와 새 독립 구현을 동일한 seed 42, batch 256, 500 updates로 CPU 실행했다. 모든 기록된 평가 지표와 최종 model.state_dict tensor가 정확히 일치했다.

| Step | Sliced Wasserstein-1 | 목표 cell 내부 비율 | 점유된 목표 cell |
|---:|---:|---:|---:|
| 0 | 0.480083 | 0.581055 | 2 |
| 100 | 0.108893 | 0.452881 | 8 |
| 500 | 0.039223 | 0.530762 | 8 |

거리 감소와 cell coverage는 확인했지만, checkerboard의 밀도 재현이 충분하다는 의미는 아니다. 이 검증은 코드 분리에 대한 회귀 테스트이며, 기본 field의 우월성이나 최종 이미지 성능을 입증하지 않는다. 실제 L40S/CIFAR 재학습, ConvNeXt pretrained weight 경로, FID 및 JAX 전체 parity는 새로 검증하지 않았다. 이전 모델은 보관본이며 본 업데이트에서 공식 코드와 발견했던 epsilon/warmup 차이를 수정하지 않았다.
