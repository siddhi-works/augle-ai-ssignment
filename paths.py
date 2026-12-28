"""Where the photo collections and training results are kept. Set PPE_STORE to use another folder."""
import os
from pathlib import Path

STORE = Path(os.environ.get("PPE_STORE", "D:/Downloads new"))
