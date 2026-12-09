#!/usr/bin/env python3

import time
import numpy.random as npr
import os

from locations import Run_name

os.environ["OMP_NUM_THREADS"] = "1"  #
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"  #
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
import target_class
from locations import Simulated_star_folder
# from pipeline_parameters import *
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--target_id", type=str, nargs=1, help="KIC number", default="000000000")
parser.add_argument("--period", type=str, nargs=1, help="period, days", default="100")
args = parser.parse_args()
Target_id = args.target_id
if isinstance(Target_id, list):
    Target_id = Target_id[0]
Period = args.period
if isinstance(Period, list):
    Period = Period[0]
Period = float(Period)

targ = target_class.KeplerTarget(target_id=Target_id,
                                 simulated_red_star=True,  # Warning: in run_12, it was a saved white star
                                 load_pickled_attributes=False,
                                 data_location=None,
                                 output_location=Simulated_star_folder)
targ.unpickle_small_attributes()
# The KeplerLightCurve object is created inside the method, no need in initialization.
npr.seed(None)
rt = npr.rand() * 10.  # make it sleep random number of seconds because maybe many jobs will want to access the same file...
time.sleep(rt)
targ.run_timeslides(central_period=Period, use_period_chunks=True, use_shuffling_pieces=True)


