#!/usr/bin/env bash
# Link the unpacked data package (data_core) into the locations the scripts read from.
# usage: bash link_data.sh /path/to/data_core
set -euo pipefail
D=$(cd "${1:?usage: bash link_data.sh /path/to/data_core}" && pwd)
R=$(cd "$(dirname "$0")" && pwd)
[ -d "$D/02_policies" ] || { echo "$D does not look like data_core (no 02_policies/)"; exit 1; }

link() {  # link <target in data_core> <path in repo>
  mkdir -p "$(dirname "$R/$2")"
  if [ -e "$R/$2" ] && [ ! -L "$R/$2" ]; then echo "skip $2 (exists and is not a link)"; return; fi
  ln -sfn "$D/$1" "$R/$2"; echo "$2 -> $D/$1"
}

link 02_policies                                           logs/rsl_rl/paper
link 03_results_2.1_2.2/pouring_five_pairs_1792_conditions outputs/exp2.1/pouring_unified1792_5seed
link 03_results_2.1_2.2/transport_route10_pairs_seeds42_43_45 outputs/exp2.1/transport_route10_seeds42_43_45
link 03_results_2.1_2.2/replays_fixed_motion_E0_E4         outputs/exp2.2/replay_fixed_motion_E0_E4
link 01_materials/slip_probe_simulation_grid128            outputs/exp2.3/slip_probe_grid128
echo
echo "Now run:  export RHEO_DATA=$D RHEO_OUT=$R/outputs/analysis"
