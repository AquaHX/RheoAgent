"""Locations of the data package (set RHEO_DATA) and of the outputs written by the analysis (set RHEO_OUT)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('RHEO_DATA', REPO / 'data'))
OUT = Path(os.environ.get('RHEO_OUT', REPO / 'outputs')); OUT.mkdir(parents=True, exist_ok=True)

MAPS = DATA / '04_maps_2.3/frozen_maps_and_plans'
PANELS = DATA / '04_maps_2.3/simulated_panels'
LOOKUP = DATA / '04_maps_2.3/literature_lookup'
TRANSPORT_SEED43 = DATA / '03_results_2.1_2.2/transport_route10_pairs_seeds42_43_45/seed43/evaluation'
TRIALS = DATA / '05_robot_tests/physical_trials'
M_STAR = DATA / '05_robot_tests/simulated_m_star'
