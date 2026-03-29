"""
Backward-compatible wrapper around the paper-facing demo entrypoint.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_developmental_affordance import run_paper_benchmark, run_paper_mvp


if __name__ == "__main__":
    run_paper_mvp()
    print()
    run_paper_benchmark()
