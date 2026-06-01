"""Config for ml-research. Reads the shared IB pipeline DB read-only."""
import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://ib_user@localhost:5432/ib_stock")

FEATURE_WINDOW = 60   # trailing bars used to compute indicators at each bar
N_FOLDS = 5           # chronological walk-forward folds
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

# --- Phase 3: QLoRA distillation of Claude recommendations into a local model ---
CLAUDE_MODEL_PREFIX = "claude"          # signals.model LIKE 'claude%' are the teacher rows
MIN_RECOMMENDATION_CHARS = 80           # drop truncated/empty teacher outputs
DATASET_PATH = os.path.join(ARTIFACT_DIR, "distill.jsonl")
ADAPTER_DIR = os.path.join(ARTIFACT_DIR, "qlora_adapter")
GGUF_DIR = os.path.join(ARTIFACT_DIR, "gguf")

# 4-bit base sized for an 8GB GPU; override with BASE_MODEL to swap the student model.
BASE_MODEL = os.getenv("BASE_MODEL", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")
MAX_SEQ_LEN = 4096          # ~40 hourly bars + recommendation fit comfortably
LORA_RANK = 16
LORA_ALPHA = 16
EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 2
GRAD_ACCUM = 4              # effective batch = BATCH_SIZE * GRAD_ACCUM
