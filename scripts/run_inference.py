import fire
import torch

from paligemma.device import DTYPES, pick_device
from paligemma.generation import test_inference
from paligemma.loading import load_model_and_processor


def main(
    model_path: str = None,
    prompt: str = None,
    image_file_path: str = None,
    max_tokens_to_generate: int = 100,
    temperature: float = 0.8,
    top_p: float = 0.9,
    do_sample: bool = False,
    only_cpu: bool = False,
    dtype: str = "float32",
):
    assert dtype in DTYPES, f"dtype must be one of {list(DTYPES)}"

    device = pick_device(only_cpu)

    print("Device in use: ", device)

    print(f"Loading model ({dtype})")
    model, processor = load_model_and_processor(model_path, device, dtype)

    print("Running inference")
    with torch.no_grad():
        test_inference(
            model,
            processor,
            device,
            prompt,
            image_file_path,
            max_tokens_to_generate,
            temperature,
            top_p,
            do_sample,
        )


if __name__ == "__main__":
    fire.Fire(main)
