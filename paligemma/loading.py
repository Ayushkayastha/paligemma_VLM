import glob
import json
import os
from typing import Tuple

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from .config import PaliGemmaConfig
from .device import DTYPES
from .language.rotary import GemmaRotaryEmbedding
from .model import PaliGemmaForConditionalGeneration
from .processor import PaliGemmaProcessor
from .vision.embeddings import SiglipVisionEmbeddings


def load_hf_model(model_path: str, device: str) -> Tuple[PaliGemmaForConditionalGeneration, AutoTokenizer]:
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    assert tokenizer.padding_side == "right"

    # Find all the *.safetensors files
    safetensors_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    assert safetensors_files, f"No .safetensors files found in {model_path}"

    # Load the model's config
    with open(os.path.join(model_path, "config.json"), "r") as f:
        model_config_file = json.load(f)
        config = PaliGemmaConfig(**model_config_file)

    # Create the model skeleton on the "meta" device (no memory, no random init), then
    # allocate empty CPU storage for it; the real weights are filled in below.
    with torch.device("meta"):
        model = PaliGemmaForConditionalGeneration(config)
    model = model.to_empty(device="cpu")
    # Non-persistent buffers are not in the checkpoint, so recompute them.
    for module in model.modules():
        if isinstance(module, SiglipVisionEmbeddings):
            module.position_ids = torch.arange(module.num_positions).expand((1, -1))
        elif isinstance(module, GemmaRotaryEmbedding):
            module.inv_freq = 1.0 / (module.base ** (torch.arange(0, module.dim, 2, dtype=torch.int64).float() / module.dim))

    # Load the weights shard by shard. assign=True makes the loaded tensors become the
    # parameters (instead of copying into them), so the full weights never exist twice in RAM.
    loaded_keys = set()
    for safetensors_file in safetensors_files:
        tensors = {}
        with safe_open(safetensors_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        model.load_state_dict(tensors, strict=False, assign=True)
        loaded_keys.update(tensors.keys())
        del tensors

    # lm_head is tied to the token embeddings, so it is not stored in the checkpoint
    missing = set(model.state_dict().keys()) - loaded_keys - {"language_model.lm_head.weight"}
    assert not missing, f"Weights missing from checkpoint: {sorted(missing)[:10]}"

    # Tie weights
    model.tie_weights()

    model = model.to(device)

    return (model, tokenizer)


def load_model_and_processor(
    model_path: str, device: str, dtype: str
) -> Tuple[PaliGemmaForConditionalGeneration, PaliGemmaProcessor]:
    # Load on CPU, cast to the requested precision, then move to the device, so the
    # full float32 weights (~12 GB) never have to fit on the GPU at the same time.
    # Load on CPU first, cast, then move: the full float32 weights (~12 GB) never sit
    # on the GPU, which on a 16 GB Mac pushes everything into swap.
    model, tokenizer = load_hf_model(model_path, "cpu")
    model = model.to(DTYPES[dtype]).to(device).eval()
    if device == "mps":
        torch.mps.empty_cache()

    num_image_tokens = model.config.vision_config.num_image_tokens
    image_size = model.config.vision_config.image_size
    processor = PaliGemmaProcessor(tokenizer, num_image_tokens, image_size)

    return model, processor
