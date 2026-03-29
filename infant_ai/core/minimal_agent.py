"""
Compatibility wrapper around the paper-facing DevelopmentalAffordanceAgent.
"""

from ..research.developmental_affordance_agent import DevelopmentalAffordanceAgent


class MinimalDevelopmentalAgent(DevelopmentalAffordanceAgent):
    """Backward-compatible alias for the previous minimal agent name."""

    pass
