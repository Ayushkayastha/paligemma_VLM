#!/bin/bash

# Run from the project folder no matter where the script is called from
cd "$(dirname "$0")/.."

MODEL_PATH="./checkpoints/paligemma-3b-pt-224"
PROMPT="describe the image"
IMAGE_FILE_PATH="test_images/images.jpeg"
MAX_TOKENS_TO_GENERATE=512
TEMPERATURE=0.8
TOP_P=0.9
DO_SAMPLE="False"
ONLY_CPU="False"
DTYPE="bfloat16"   # bfloat16 (~6 GB) | float32 (~12 GB, exact) | float16

.venv/bin/python scripts/run_inference.py \
    --model_path "$MODEL_PATH" \
    --prompt "$PROMPT" \
    --image_file_path "$IMAGE_FILE_PATH" \
    --max_tokens_to_generate $MAX_TOKENS_TO_GENERATE \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --do_sample $DO_SAMPLE \
    --only_cpu $ONLY_CPU \
    --dtype "$DTYPE"
