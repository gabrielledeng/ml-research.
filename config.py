"""Config for ml-research. Reads the shared IB pipeline DB read-only."""
import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://ib_user@localhost:5432/ib_stock")

FEATURE_WINDOW = 60   # trailing bars used to compute indicators at each bar
N_FOLDS = 5           # chronological walk-forward folds
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
