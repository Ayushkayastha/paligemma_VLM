# PaliGemma from scratch

## Setup

Run every command from the project folder.

### 1. Install the code

```bash
uv venv
```

```bash
uv pip install -e .
```

### 2. Download the weights

The weights are not in this repository because they are about 12 GB. They come from
[google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) on Hugging Face.

1. Sign in to Hugging Face, open the model page and accept Google's licence to get access.
2. Create a read token at https://huggingface.co/settings/tokens and log in with it:

   ```bash
   .venv/bin/hf auth login
   ```

3. Download the weights, config and tokenizer into `checkpoints/`:

   ```bash
   .venv/bin/hf download google/paligemma-3b-pt-224 --local-dir checkpoints/paligemma-3b-pt-224
   ```

If the download stops, run the same command again.

### 3. Check the files are in the right place

```
checkpoints/
└── paligemma-3b-pt-224/
    ├── config.json
    ├── model-00001-of-00003.safetensors   (5.0 GB)
    ├── model-00002-of-00003.safetensors   (5.0 GB)
    ├── model-00003-of-00003.safetensors   (1.7 GB)
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── ...
```

The code looks in this folder by default. If you keep the weights somewhere else, pass
`--model_path` to `ui/server.py`, or change `MODEL_PATH` in `scripts/launch_inference.sh`.

## Run

Web UI, then open http://localhost:8000:

```bash
.venv/bin/python ui/server.py
```

Command line (edit the prompt and image at the top of the script):

```bash
./scripts/launch_inference.sh
```

## Reading order

This follows the data from image to text. The main file of each folder is `model.py`.

1. `paligemma/processor.py`
2. `paligemma/vision/`: `embeddings.py`, `attention.py`, `encoder.py`, `model.py`
3. `paligemma/model.py`: joins vision and language
4. `paligemma/language/`: `rotary.py`, `kv_cache.py`, `attention.py`, `decoder.py`, `model.py`
5. `paligemma/generation.py`

## Updating requirements.txt

```bash
uv pip freeze --exclude-editable > requirements.txt
```
