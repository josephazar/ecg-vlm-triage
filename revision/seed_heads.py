"""Fit the frozen-feature linear heads that go with the extra LoRA seeds.

The features are already cached by `train_vlm.py head`, so this only trains small heads;
it needs a GPU because fit() keeps the head and the cached features on CUDA.

    sbatch ... code/job.sh seed_heads.py
"""
from protocol import manifest
from qwen import setup
from train_vlm import cache_features, fit

SETTINGS = ((2000, 1), (2000, 2), (1000, 0), (1000, 7), (500, 0), (500, 7))


def main():
    processor, base = setup(42)
    df = manifest()
    frozen = cache_features(processor, base, df)   # reads feature_cache/, no forward passes
    for budget, seed in SETTINGS:
        fit("head", budget, seed, processor, base, df, frozen)


if __name__ == "__main__":
    main()
