from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.2

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "listings.csv.gz"   # Inside Airbnb, İstanbul, 25 Eylül 2026
FIG_DIR = ROOT / "figures"