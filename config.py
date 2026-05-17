from pathlib import Path
import torch


# Всякие пути
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "poems.csv"
TOKENIZER_PATH = DATA_DIR / "bpe_tokenizer.json"
MODEL_LAST = DATA_DIR / "transformer.pth"
BEST_MODEL = DATA_DIR / "best_transformer.pth"

# Токенизатор
VOCAB_SIZE = 8192

# Гиперпараметры модельки
MAX_SEQ_LEN = 64
D_MODEL = 512
NUM_LAYERS = 6
NUM_HEADS = 8
D_FF = 2048
DROPOUT = 0.1

# Параметры для обучения
BATCH_SIZE = 64
LR = 3e-4
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_PAIRS = float("inf")
WARMUP = 0.1
SEED = 67