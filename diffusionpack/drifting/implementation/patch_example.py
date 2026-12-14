import torch

from .dit import PatchEmbedding, patchify


def main():
    torch.manual_seed(42)
    noise = torch.randn(2, 3, 32, 32)
    embedding = PatchEmbedding()
    patches = patchify(noise, embedding.patch_size)
    tokens = embedding(noise)
    loss = tokens.square().mean()
    loss.backward()
    print("Noise:", tuple(noise.shape))
    print("Patches:", tuple(patches.shape))
    print("Weight:", tuple(embedding.patch_embed.weight.shape))
    print("Tokens:", tuple(tokens.shape))
    print("Weight gradient norm:", embedding.patch_embed.weight.grad.norm().item())


if __name__ == "__main__":
    main()
