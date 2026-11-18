"""Replay recorded action sequences in Pouring (Results 2.2: fixed-motion E1 and partner E2 replays).

Entry point of pouring_replay_backend.py; arguments as collect_dynamic_pouring.py plus --replay-spec. Rewritten
2026-11-12 after the 2026-10-14 file was lost; called by script/EXP/exp2.2/replay_pouring/queue_pouring.sh.
Transport replays use script/EXP/exp2.2/replay_route10/.
"""
import argparse
from pathlib import Path
import sys
from shared import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['pouring'],default='pouring')
    parser.add_argument('--scheduler',choices=['static','dynamic'],default='dynamic')
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--replay-spec',type=Path,required=True,help='npz from build_spec.write: offsets, actions, material_row')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-envs',type=int,default=256)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--model',choices=['oracle','blind_all'],required=True)
    parser.add_argument('--snapshot-stride',type=int,default=10)
    parser.add_argument('--no-scenes',action='store_true')
    parser.add_argument('--particle-stride',type=int,default=0)
    parser.add_argument('--model-manifest',type=Path,required=True)
    parser.add_argument('--audit-lane-isolation',action='store_true')
    args=parser.parse_args()
    if args.num_envs<1 or args.snapshot_stride<1 or args.particle_stride<0 or (args.limit is not None and args.limit<1):
        parser.error('Counts must be positive; particle stride may be zero.')
    sys.path.insert(0,str(ROOT/'source'))
    from pouring_replay_backend import run
    run(args)


if __name__=='__main__':main()
