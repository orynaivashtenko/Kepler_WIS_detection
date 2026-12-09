#!/usr/bin/env python3
"""
Job files for runfile_koi_tce_coincidence_removal_check.py: one job per run-15 trigger whose star has at least one known
KOI or DR25 TCE.

CHANGED 2026-12-08 (user): this script only selects the triggers and writes the job files. It no longer matches the
triggers to the KOIs/TCEs and writes no coincidence tables: every job computes, for its own trigger, the coincidences with
all the KOIs and TCEs of the star, their chance probabilities, the vetting and the coincidence stories (all in
<tid>_anti_coincidence_info.json). The results of all the jobs are collected afterwards by a separate analysis script.

1. Stars with a known object: the kepid of every row of the DR25 KOI table, of the cumulative KOI table and of the DR25 TCE
   table (any disposition).
2. Triggers: threshold_crossing_kid_info.txt, one per star (load_triggers_unique, the trigger of the last main search).
   Selected: the triggers whose star is in 1.
3. One job per selected trigger, running the runfile with the cumulative and the DR25 KOI tables, the TCE table and the
   robovetter output. Rerunning into an existing saving folder is safe: the runfile deletes the previous outputs of the
   target (including <tid>_problems.txt) before it starts; job, output and error files are overwritten.

Writes only: the job/output/error subfolders <job_prefix> of hpc/jobs, hpc/outputfiles, hpc/errorfiles (job files only,
nothing is submitted), and the folder <saving_folder>/<tid> of every selected trigger. All created files and folders get
mode 777.

"""
import os
core_num = "1"
os.environ["OMP_NUM_THREADS"] = core_num
os.environ["OPENBLAS_NUM_THREADS"] = core_num
os.environ["MKL_NUM_THREADS"] = core_num
os.environ["VECLIB_MAXIMUM_THREADS"] = core_num
os.environ["NUMEXPR_NUM_THREADS"] = core_num
import sys
sys.dont_write_bytecode = True
import argparse

# As in the other runfiles: the pipeline is the parent folder of this runfiles folder. Only `locations` (light, no
# numpy/matplotlib) is imported here, to take the default paths from it.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
import locations as locs

parser = argparse.ArgumentParser()
parser.add_argument("--pipeline_folder", type=str, default=os.path.dirname(SCRIPT_DIR))
parser.add_argument("--runfile", type=str, default=os.path.join(SCRIPT_DIR, 'runfile_koi_tce_coincidence_removal_check.py'))
parser.add_argument("--data_location", type=str, default=locs.Data_location)
parser.add_argument("--triggers_file", type=str, default=locs.Threshold_crossing_list_file)
parser.add_argument("--koi_dr25_table_file", type=str, default=locs.Koi_dr25_table_file)
parser.add_argument("--koi_cumulative_table_file", type=str, default=locs.Koi_cumulative_table_file)
parser.add_argument("--tce_table_file", type=str, default=locs.Tce_table_for_coincidences_file)
parser.add_argument("--robovetter_file", type=str,
                    default=locs.Robovetter_file,
                    help="DR25 robovetter output, passed to the runfile (vetting of the TCEs)")
parser.add_argument("--hpc_folder", type=str, default=os.path.join(locs.Run_technical_folder, 'hpc'))
parser.add_argument("--saving_folder", type=str, default=os.path.join(locs.Run_outputs_folder, 'triggers_anti_coincidence_koi'),
                    help="output folder of the runfile (its --saving_folder)")
parser.add_argument("--job_prefix", type=str, default='anti_coincidence_koi')
parser.add_argument("--queue", type=str, default='short')
parser.add_argument("--mem_per_job_gb", type=str, default='3.9')
All_modes = ['search_masks', 'all_kois', 'all_kois_tces', 'all_kois_tces_wide', 'all_kois_tces_half', 'all_kois_tces_secondaries']
parser.add_argument("--modes", type=str, nargs='+', default=All_modes, choices=All_modes,
                    help="modes passed to the runfile (it runs them in this order); 'search_masks' repeats the main-search masking. "
                         "With all 6 modes a job conditions the light curve up to 6 times")
parser.add_argument("--n_triggers_max", type=int, default=None, help="only the first n triggers of the trigger file (for testing)")
args = parser.parse_args()

sys.path.append(args.pipeline_folder)
import numpy as np
from astropy.table import Table
import file_operations as fop
from trigger_functions import load_triggers_unique

# never write into the main-search folders
read_only_folders = [locs.Output_location, locs.Trigger_lists_folder, locs.Triggers_plots_location]
read_only_folders += [os.path.dirname(args.triggers_file), args.pipeline_folder, args.data_location]
jobs_folder, outputfiles_folder, errorfiles_folder = [os.path.join(args.hpc_folder, f, args.job_prefix) for f in ['jobs', 'outputfiles', 'errorfiles']]
for path in [jobs_folder, outputfiles_folder, errorfiles_folder, args.saving_folder]:
    for read_only in read_only_folders:
        assert os.path.commonpath([os.path.abspath(path), os.path.abspath(read_only)]) != os.path.abspath(read_only), f'{path} is inside the read-only folder {read_only}'
for file in [args.runfile, args.koi_dr25_table_file, args.koi_cumulative_table_file, args.tce_table_file, args.robovetter_file]:
    assert os.path.isfile(file), f'{file} not found'


def chmod_777_if_owned(path):
    """Set mode 777 on path if it belongs to the user running the script (chmod on another user's path raises PermissionError).

    :param path: file or folder
    """
    if os.stat(path).st_uid == os.getuid():
        os.chmod(path, 0o777)


def make_dir_777(folder):
    """Create folder (and missing parents) and set mode 777 on it if it belongs to the user running the script.

    :param folder: path of the folder
    """
    os.makedirs(folder, exist_ok=True)
    chmod_777_if_owned(folder)


def star_ids(file):
    """The 9-digit target ids of all the rows of a catalog (column kepid).

    :param file: csv catalog with a kepid column
    :returns: set of str
    """
    return {str(k).rjust(9, '0') for k in Table.read(file, comment='#', format='ascii.csv')['kepid']}


koi_stars = star_ids(args.koi_dr25_table_file) | star_ids(args.koi_cumulative_table_file)
tce_stars = star_ids(args.tce_table_file)
print(len(koi_stars), 'stars with a KOI,', len(tce_stars), 'with a DR25 TCE,', len(koi_stars | tce_stars), 'with either')

# triggers; selection: the star has at least one KOI or one TCE
target_ids, integral_scores, stats, pers, ftts, gauss_stats, templates = load_triggers_unique(file=args.triggers_file)
if args.n_triggers_max is not None:
    target_ids, pers, ftts = target_ids[:args.n_triggers_max], pers[:args.n_triggers_max], ftts[:args.n_triggers_max]
target_ids = [str(t).rjust(9, '0') for t in target_ids]
has_koi = np.array([t in koi_stars for t in target_ids], dtype=bool)
has_tce = np.array([t in tce_stars for t in target_ids], dtype=bool)
is_selected = has_koi | has_tce
print(len(target_ids), 'triggers; star with a KOI:', has_koi.sum(), ', with a TCE:', has_tce.sum(), ', selected:', is_selected.sum())

# folders and job files
for folder in [jobs_folder, outputfiles_folder, errorfiles_folder, args.saving_folder]:
    make_dir_777(folder)
for i in np.flatnonzero(is_selected):
    tid = target_ids[i]
    make_dir_777(os.path.join(args.saving_folder, tid))
    job_name = f'{args.job_prefix}_{tid}'
    job_file = os.path.join(jobs_folder, job_name + '.bsub')
    # 'python <runfile>' does not need the runfile to be executable
    fop.write_job_file(code_file='python ' + args.runfile, jobname=job_name, job_file=job_file, queue=args.queue, mem_per_job_gb=args.mem_per_job_gb,
                       output_file=os.path.join(outputfiles_folder, job_name + '.out'), error_file=os.path.join(errorfiles_folder, job_name + '.err'),
                       output_error_overwrite=True, arg_jobind=False,
                       other_args=[['target_id', tid], ['period', repr(float(pers[i]))], ['ftt', repr(float(ftts[i]))],
                                   ['koi_table_file', args.koi_cumulative_table_file], ['koi_dr25_table_file', args.koi_dr25_table_file],
                                   ['tce_table_file', args.tce_table_file], ['robovetter_file', args.robovetter_file],
                                   ['data_location', args.data_location], ['pipeline_folder', args.pipeline_folder], ['saving_folder', args.saving_folder],
                                   ['modes', ' '.join(args.modes)]])
    chmod_777_if_owned(job_file)
print(is_selected.sum(), 'job files in', jobs_folder)

# run this script itself as a job (the quotes keep the whole command inside the job; the environment is chosen as in
# file_operations.write_job_file):
