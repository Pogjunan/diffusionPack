# Step 2. DiT — Patch Embedding

논문 §4와 Appendix A.2. 현재 구현 범위는 DiT의 입력 token을 만드는 곳까지다.

## 수식

- Noise: [B,3,32,32]
- Patch size: 2 × 2, grid 16 × 16, N = 256, patch dimension = 12.
- Patchify: [B,3,32,32] → [B,256,12]. 이 연산 자체에는 학습 파라미터가 없다.
- h_i = W_patch p_i + b_patch, W_patch: [384,12], b_patch: [384].
- Tokens: [B,256,384]. 아직 완성된 생성 표본 x가 아니다.

## Pseudocode

```python
noise = randn(B, 3, 32, 32)
patches = patchify(noise, patch_size=2)
patch_embedding = Linear(12, 384)
tokens = patch_embedding(patches)
```

## 현재 실행 코드와 대응

| 연산 | 파일 및 줄 |
|---|---|
| Patchify | `implementation/dit.py` 4–11 |
| Patch Embedding | `implementation/dit.py` 14–24 |
| 직접 실행 | `implementation/patch_example.py` 6–18 |

## 기존 코드 및 저자와 비교

- `previous/dit.py`: `DriftingDiT` 72–151. 이전 generator는 positional embedding 및 conditioning, attention, output projection도 포함한다. 현재 학습용 DiT에는 그 연산들을 미리 넣지 않았다.
- Patch embedding의 weight 및 bias 초기화는 기존과 같은 Xavier uniform, zero bias로 유지했다.
- [저자 generator.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/models/generator.py)의 `LightningDiT.__call__`에서 BHWC 입력을 patch-major 순서로 재배열하고 선형변환을 한다. PyTorch BCHW와 축 표현은 다르지만 patch의 값 순서는 맞춘다.
- 이전 모델의 실제 weight/bias를 복사한 상태에서 patch embedding 출력의 정확한 일치를 테스트한다. 독립 초기화한 module이 같은 난수 weight를 가진다고 가정하지 않는다.

다음 구현: Positional Embedding. 위치의 의미를 이해하고 pseudocode를 쓴 후 기존 및 저자 구현과 대조한다. 아직 학습용 코드에 추가하지 않는다.
