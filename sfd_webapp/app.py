"""Free Hugging Face Spaces (Gradio SDK) entrypoint launching our FastAPI SFD Web App."""

from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
os.chdir(BASE_DIR)

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import uvicorn

try:
    import spaces  # type: ignore

    @spaces.GPU
    def _hf_gpu_hook():
        return None
except ImportError:
    pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, log_level="warning")
