"""
run_pipeline.py
===============
Standalone CLI entry point for SignCleaningPipeline in modules/pipeline.py.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.pipeline import main


if __name__ == "__main__":
    main()
