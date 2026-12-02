import os
import sys
from pathlib import Path

os.environ["PHARMAGUIDE_FORCE_HASHING"] = "1"  # fast, offline tests
os.environ["GEMINI_API_KEY"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
