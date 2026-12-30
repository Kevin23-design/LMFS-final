"""Optional local reference cards used exclusively for excluding overlap."""

import os
import json
from pathlib import Path

cards = os.getenv("LMFS_DEV_CARDS")
dev = json.loads(Path(cards).read_text()) if cards else []
