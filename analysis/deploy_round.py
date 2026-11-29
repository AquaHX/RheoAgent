"""Frozen tolerance maps and published ranges used by the Results 2.3 analysis."""
import deploy_maps_v2 as dm
from paths import LOOKUP, OUT

D = dm.OUT                                                                 # frozen maps (read)
PLANS_OUT = OUT                                                            # plans written by this analysis
LOOKUP_DECISIONS = LOOKUP / 'registration/lookup_decisions_20261113.json'  # published ranges of the 36 materials
