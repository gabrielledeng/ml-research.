"""QLoRA fine-tune a local model to reproduce Claude's recommendations, then export
it for Ollama so the pipeline's free `/api/recommend_local` path gets Claude-quality output.

Distillation, not forecasting — targets are Claude's stored `signals` text (see dataset.py).
Trains a LoRA adapter with unsloth + trl on a 4-bit base (fits an 8GB GPU), then optionally
exports a GGUF + Ollama Modelfile.

The training stack (unsloth/torch/trl/datasets) is imported lazily inside the functions so
importing this module — and running the dataset tests — never requires a GPU. The unsloth/trl
APIs move fast; if a kwarg is rejected, expect a one-line tweak at the SFT call.

Run:
    pipenv install --categories finetune     # GPU training stack, once
    pipenv run python dataset.py              # build artifacts/distill.jsonl
    pipenv run python finetune.py             # train + export GGUF
"""
import logging
import os

from config import (ADAPTER_DIR, BASE_MODEL, BATCH_SIZE, DATASET_PATH, EPOCHS, GGUF_DIR,
                    GRAD_ACCUM, LEARNING_RATE, LORA_ALPHA, LORA_RANK, MAX_SEQ_LEN)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OLLAMA_MODEL_NAME = "ib-recommender"  # `ollama create ib-recommender -f Modelfile`


def _load_model():
    """Load the 4-bit base and wrap it with a LoRA adapter (unsloth)."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    return model, tokenizer


def _load_dataset(tokenizer, dataset_path):
    """Load the JSONL chat examples and render them with the model's chat template."""
    from datasets import load_dataset

    ds = load_dataset("json", data_files=dataset_path, split="train")
    return ds.map(lambda ex: {
        "text": tokenizer.apply_chat_template(ex["messages"], tokenize=False,
                                              add_generation_prompt=False),
    })


def train(dataset_path: str = DATASET_PATH):
    """Fine-tune and save the LoRA adapter to ADAPTER_DIR. Returns (model, tokenizer)."""
    from trl import SFTConfig, SFTTrainer

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found — run `python dataset.py` first.")

    model, tokenizer = _load_model()
    dataset = _load_dataset(tokenizer, dataset_path)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LEN,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            logging_steps=10,
            seed=42,
            report_to="none",
            output_dir=os.path.join(ADAPTER_DIR, "checkpoints"),
        ),
    )
    trainer.train()

    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    logger.info("LoRA adapter saved to %s", ADAPTER_DIR)
    return model, tokenizer


def export_gguf(model, tokenizer, quant: str = "q4_k_m") -> str:
    """Merge + quantize to GGUF and emit an Ollama Modelfile pointing at it."""
    import glob

    model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method=quant)

    # unsloth's output filename varies by version — locate it rather than guess.
    found = sorted(glob.glob(os.path.join(GGUF_DIR, "*.gguf")))
    if not found:
        raise FileNotFoundError(f"No .gguf produced in {GGUF_DIR}")
    gguf = os.path.basename(found[-1])
    modelfile = os.path.join(GGUF_DIR, "Modelfile")
    with open(modelfile, "w") as f:
        f.write(f"FROM ./{gguf}\n")
    logger.info("GGUF + Modelfile in %s — load with:\n"
                "  ollama create %s -f %s\n"
                "then set OLLAMA_MODEL=%s in the pipeline.",
                GGUF_DIR, OLLAMA_MODEL_NAME, modelfile, OLLAMA_MODEL_NAME)
    return modelfile


if __name__ == "__main__":
    model, tokenizer = train()
    export_gguf(model, tokenizer)
