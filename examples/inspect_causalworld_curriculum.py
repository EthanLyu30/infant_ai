"""
Inspect the optional CausalWorld phase plan without requiring the package.
"""

import sys
import os
from pprint import pprint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.causalworld_adapter import CausalWorldAdapter


def main():
    adapter = CausalWorldAdapter(task_generator_id="general")
    print("=" * 72)
    print("  CausalWorld Phase Plan")
    print("=" * 72)
    print(adapter.official_installation_notes())
    print()
    pprint(adapter.phase_manifest())


if __name__ == "__main__":
    main()
