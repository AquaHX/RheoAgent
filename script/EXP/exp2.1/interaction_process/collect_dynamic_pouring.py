"""Independent candidate entry point; never modifies the running static collector."""
import argparse
from pathlib import Path
import sys
from shared import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scheduler',choices=['static','dynamic'],default='dynamic',help='Same fixed fresh-lane initializer; static waits for all lanes, dynamic refills immediately.')
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-envs',type=int,default=256)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--model',choices=['oracle','blind_all'])
    parser.add_argument('--snapshot-stride',type=int,default=10)
    parser.add_argument('--no-scenes',action='store_true')
    parser.add_argument('--particle-stride',type=int,default=10)
    parser.add_argument('--model-manifest',type=Path,required=True)
    parser.add_argument('--audit-lane-isolation',action='store_true',help='Small-test only: exact before/after particle/cup/counter/material checks on other active lanes at every reassignment.')
    parser.add_argument('--record-observations',action='store_true')
    parser.add_argument('--descriptor-coordinate',choices=['rho','K','yield_stress','flow_index','slip_length'])
    parser.add_argument('--descriptor-normalized-value',type=float)
    parser.add_argument('--descriptor-window',type=float,nargs=2)
    args=parser.parse_args()
    if args.num_envs<1 or args.snapshot_stride<1 or args.particle_stride<0 or (args.limit is not None and args.limit<1):
        parser.error('Counts must be positive; particle stride may be zero.')
    if args.descriptor_coordinate:
        if args.model!='oracle':parser.error('Input intervention is an explicit single-M0 diagnostic only.')
        if args.descriptor_normalized_value is None or not -1<=args.descriptor_normalized_value<=1:
            parser.error('Input intervention value must lie in [-1,1].')
        if not args.descriptor_window or not 0<=args.descriptor_window[0]<args.descriptor_window[1]:
            parser.error('Provide a valid row-local time window.')
    sys.path.insert(0,str(ROOT/'source'))
    from pouring_dynamic_backend import run
    run(args)


if __name__=='__main__':main()
