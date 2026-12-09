#!/usr/bin/env python3
"""
Mini-search of one period chunk with all the KOIs (and then all the KOIs and all the DR25 TCEs) of the target masked.

For one run-15 trigger (target_id, period, ftt) this runfile repeats the steps of the main search
(target_class.KeplerTarget.run_main_search -> run_ses_search -> run_periodicity_search), with two changes:
1. instead of mask_koi_planet (which masks only confirmed and bright candidate KOIs), ALL the KOIs of the target are
   masked, and in the second mode also all the DR25 TCEs of the target. Every KOI is masked with the union of all the
   ephemerides that are available for it: TTV times of the pipeline KOI pickle (when the KOI is in the TTV catalog),
   the linear ephemeris of the pickle, of the cumulative KOI table and of the DR25 KOI table (see get_objects_to_mask);
2. the periodicity search is run only on the period chunk whose period grid contains the main-search period
   (select_chunk). The chunk index of the main search (best_best_candidates_concat_index) is NOT a chunk index: it
   counts only the chunks that were searched (chunks with too few possible transits are skipped), so it is not used.
If the shortest masked period is shorter than `p_short_main_wf`, the whitening filters of the main search (from its
conditioned data) are used instead of measuring the PSD on the heavily masked light curve.

Modes (masking of the mini-search; each mode conditions the light curve again and searches the same period chunk):
- search_masks: the main-search masking (mask_koi_planet with the pipeline_parameters defaults), a reproduction check;
- all_kois: all the KOIs masked;
- all_kois_tces: all the KOIs and all the DR25 TCEs masked;
- all_kois_tces_wide: as all_kois_tces, every mask widened on each side by max(wide_nsigma x timing sigma of the
  ephemeris at that cycle, wide_min_duration_fraction x duration) (only the cumulative KOI table has timing errors;
  the DR25 KOI table, the TCE table and the TTV times get only the duration part);
- all_kois_tces_half: as all_kois_tces, and the "FP objects" are also masked at phase 0.5 (with period P/2), against
  secondary eclipses of circular eclipsing binaries. FP objects: FALSE POSITIVE KOIs (cumulative-table disposition, DR25
  KOI table if not in the cumulative table) and the TCEs that are not the ephemeris of, nor DR25-linked to, a CANDIDATE
  or CONFIRMED KOI. Skipped if the target has no FP object;
- all_kois_tces_secondaries: in the all_kois_tces mini-search (everything masked), every FP object period is searched
  for a secondary eclipse at any phase (eccentric binaries), with the periodicity search of the pipeline
  (search_periodicity_over_chunks) on a grid of ONE period (make_periods_array(P, P) + the safety bins of the search; no
  chunk selection), all phases and templates, MES veto. A secondary whose statistic is larger than secondary_stat_factor x the
  main-search best_stat is masked (mask_duration_factor x its template duration), and this mode repeats all_kois_tces
  with these masks added. Skipped if no secondary is masked. Needs all_kois_tces.

Panels of the figure, top to bottom: main search; search_masks at the main-search ephemeris; search_masks at its own
best trigger; all_kois and all_kois_tces at the main-search ephemeris; all_kois and all_kois_tces at their own best
triggers; then for each of all_kois_tces_wide, all_kois_tces_half (only if the trigger survived all_kois_tces, i.e. the
statistic at the main-search ephemeris is >= Score_candidate_search) and all_kois_tces_secondaries (only if it ran):
at the main-search ephemeris, then at its own best trigger.

Every legend of the figure reports the values of the search shown in its panel:
- main search: its trigger, folded with its template on its conditioned data;
- mini-search folded on the main-search ephemeris: ALWAYS folded with the main-search template; the legend gives the
  template-marginalized statistic of the mini-search at the grid point of the main-search ephemeris, the SNR^2 of the
  main-search template there (statistics_periodic, the statistic of that one template before the marginalization), the
  integral score there (can be inflated by a neighbouring peak when the point is not a peak) and, for information, the
  best template there;
- mini-search folded on its own best trigger: its best trigger and best template (maximized over templates).
The coincidences of the triggers with the KOIs and TCEs are computed with find_koi_name / find_tce_match (the rules of
the KOI/TCE coincidence tables of create_jobs_koi_tce_coincidence.py). Since 2026-12-07 they return, for every KOI and
TCE, its category (exact_coincidence, harmonics, coincident_transits, same_or_harmonic_period_different_phase, none),
the coincident trigger transits and the period relation; everything is saved in the json and printed below the figure.
CHANGED 2026-12-08: the chance probabilities are computed by chance_coincidence_probabilities (catalog_functions; the
derivation is in Kepler_catalog_paper/notes/chance_coincidence_probability.tex) for every KOI and every TCE that is not
the ephemeris of a KOI (such a TCE is the same object as its KOI and is counted once), and for all of them together
(p_total). The data coverage is the distance-to-hole rule of the pipeline on the light curve as loaded (before any
masking), with the template duration of each trigger. Every KOI and TCE also gets its vetting in plain words
(vetting_summary: KOIs from the cumulative KOI table flags and comment, TCEs from the DR25 robovetter output) and a
"coincidence story" (coincidence_story), both in the json and in the text below the figure.
The json file has a list "warnings" (code, object, text), also printed at the bottom of the figure: period harmonics
of the trigger and the KOIs/TCEs at the same or at another phase (FP objects flagged), KOIs whose catalog ephemeris or
duration disagrees with their own DR25 TCE (under-masking), secondary eclipses found, and which masking kills the
trigger. No warning is based on a chance-probability threshold (removed 2026-12-08); the probabilities are reported.

Outputs (ONLY in <saving_folder>/<target_id>/, created with mode 777):
    <tid>_best_periodic_scores_<mode>.npy   best periodic scores of the one-chunk search, as in the main search
    <tid>_anti_coincidence_info.json        main-search trigger, mini-search triggers, masked KOIs/TCEs, coincidences, settings
    <tid>_folded_whitened_koi_masking.png   folded whitened flux panels (see the end of this file)
    <tid>_problems.txt                      only if the pipeline reports a problem (problems file of the pipeline)
These files, from a previous run of this runfile on the same target, are deleted at the start.
Nothing is written anywhere else: the main-search output, data, triggers and plots folders are only read. The pipeline
methods that save (save_conditioned_data, save_connected_stats, pickle_small_attributes, print_dict_file, trigger
lists, history files, Locker files) are never called, output_location of the pipeline objects is None, folder
creation is disabled, the problems file of the pipeline points to the saving folder, python bytecode writing is
disabled and the matplotlib config/cache folder is a temporary folder inside the saving folder, removed at the end.

Example (LSF):
python3 runfile_koi_tce_coincidence_removal_check.py --target_id 009718066 --period 41.013538724811696 --ftt 137.78509693198976
"""

import os
core_num = "1"
os.environ["OMP_NUM_THREADS"] = core_num
os.environ["OPENBLAS_NUM_THREADS"] = core_num
os.environ["MKL_NUM_THREADS"] = core_num
os.environ["VECLIB_MAXIMUM_THREADS"] = core_num
os.environ["NUMEXPR_NUM_THREADS"] = core_num
import sys
sys.dont_write_bytecode = True  # do not write __pycache__ into the pipeline folder
import argparse
import datetime
import gc
import json
import shutil
import tempfile
import textwrap
import traceback
import warnings

# As in the other runfiles: the pipeline is the parent folder of this runfiles folder. Only `locations` (light, no
# numpy/matplotlib, so MPLCONFIGDIR below is still set before matplotlib is imported) is imported here, for the defaults.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
import locations as locs

parser = argparse.ArgumentParser()
parser.add_argument("--target_id", type=str, required=True, help="KIC number")
parser.add_argument("--period", type=float, required=True, help="period of the main-search trigger, days")
parser.add_argument("--ftt", type=float, required=True, help="first transit time of the main-search trigger, BKJD")
parser.add_argument("--pipeline_folder", type=str, default=os.path.dirname(SCRIPT_DIR))
parser.add_argument("--data_location", type=str, default=locs.Data_location)
parser.add_argument("--main_output_location", type=str, default=locs.Output_location,
                    help="output folder of the main search (READ ONLY)")
parser.add_argument("--saving_folder", type=str, default=os.path.join(locs.Run_outputs_folder, 'triggers_anti_coincidence_koi'))
parser.add_argument("--koi_table_file", type=str, default=locs.Koi_cumulative_table_file,
                    help="cumulative KOI table")
parser.add_argument("--koi_dr25_table_file", type=str, default=locs.Koi_dr25_table_file,
                    help="DR25 KOI table (primary for the coincidences, as in create_jobs_koi_tce_coincidence.py)")
parser.add_argument("--tce_table_file", type=str, default=locs.Tce_table_for_coincidences_file)
parser.add_argument("--mask_duration_factor", type=float, default=1.2, help="masked width = factor * duration, as in mask_koi_planet")
parser.add_argument("--mask_safety_cadences", type=int, default=0, help="cadences added to the mask on each side of every transit (0: same widths as mask_koi_planet in the main search)")
parser.add_argument("--ephemeris_nsigma", type=float, default=0., help="the mask of every transit of a linear cumulative-table ephemeris is widened by this many sigma of its "
                                                                         "timing uncertainty on each side (koi_period_err, koi_time0bk_err). Default 0: every mask is "
                                                                         "mask_duration_factor x duration around each catalog ephemeris, no widening")
parser.add_argument("--p_short_main_wf", type=float, default=10., help="if the shortest masked period is shorter, use the main-search whitening filters")
parser.add_argument("--ephemeris_atol", type=float, default=1e-5, help="tolerance (days) for --period, --ftt vs best_per, best_ftt of the main search")
All_modes = ['search_masks', 'all_kois', 'all_kois_tces', 'all_kois_tces_wide', 'all_kois_tces_half', 'all_kois_tces_secondaries']
parser.add_argument("--modes", type=str, nargs='+', default=All_modes, choices=All_modes,
                    help="'search_masks' repeats the main-search masking (a reproduction check of this runfile); the modes always run "
                         "in the order of the choices; all_kois_tces_secondaries needs all_kois_tces")
parser.add_argument("--wide_nsigma", type=float, default=1., help="all_kois_tces_wide: per-side widening in sigma of the timing uncertainty")
parser.add_argument("--wide_min_duration_fraction", type=float, default=0.1,
                    help="all_kois_tces_wide: minimal per-side widening, as a fraction of the duration of the object")
parser.add_argument("--secondary_stat_factor", type=float, default=1.,
                    help="all_kois_tces_secondaries: a secondary is masked if its statistic > this factor x the main-search best_stat")
parser.add_argument("--secondary_min_period", type=float, default=None,
                    help="FP objects with a shorter period are not searched for a secondary (default: 2 x the longest template duration)")
parser.add_argument("--harmonic_kmax", type=int, default=50, help="largest integer k of the period relations (P_trig = k P, P = k P_trig); "
                                                                     "period_relation_kmax of find_koi_name / find_tce_match")
parser.add_argument("--robovetter_file", type=str,
                    default=locs.Robovetter_file,
                    help="DR25 robovetter output (github.com/nasa/kepler-robovetter), for the vetting of the TCEs")
parser.add_argument("--chance_include_secondaries", action='store_true',
                    help="chance probabilities: the FP objects also have transits at phase 0.5 (secondary eclipses of circular binaries)")
parser.add_argument("--chance_points_per_window", type=int, default=20,
                    help="chance probabilities: period-grid points per narrowest coincidence window (chance_coincidence_probabilities)")
args = parser.parse_args()
modes_to_run = [m for m in All_modes if m in args.modes]
assert 'all_kois_tces_secondaries' not in modes_to_run or 'all_kois_tces' in modes_to_run, 'all_kois_tces_secondaries needs all_kois_tces'

target_id = args.target_id.rjust(9, '0')
saving_folder = os.path.abspath(args.saving_folder)
main_output_folder = os.path.join(args.main_output_location, target_id[:4], target_id)

# the saving folder must not be inside the main-search output or any other run-15 folder that is read here
read_only_folders = [os.path.join(os.path.dirname(os.path.abspath(args.main_output_location)), f) for f in ['output_run_15', 'triggers_run_15', 'triggers_plots_run_15']]
for read_only in read_only_folders + [args.main_output_location, args.data_location, args.pipeline_folder]:
    assert not os.path.commonpath([saving_folder, os.path.abspath(read_only)]) == os.path.abspath(read_only), \
        f'saving folder {saving_folder} is inside the read-only folder {read_only}'
assert os.path.isdir(saving_folder), f'saving folder {saving_folder} does not exist'
out_folder = os.path.join(saving_folder, target_id)
os.makedirs(out_folder, exist_ok=True)
if os.stat(out_folder).st_uid == os.getuid():  # chmod on another user's folder raises PermissionError
    os.chmod(out_folder, 0o777)


def out_path(filename):
    """
    Full path of a file in the target saving folder; every file this runfile writes goes through here.

    :param filename: file name without folder
    :returns: path inside out_folder
    """
    path = os.path.join(out_folder, filename)
    assert os.path.dirname(os.path.abspath(path)) == os.path.abspath(out_folder)
    return path


# a target that runs again starts clean: remove the outputs of a previous run of this runfile (the problems file of the
# pipeline is appended to, not rewritten, so old "No trigger found" lines would otherwise stay), and the temporary
# matplotlib folders of killed runs
removed_previous_outputs = []
for filename in ([f'{target_id}_problems.txt', f'{target_id}_anti_coincidence_info.json', f'{target_id}_folded_whitened_koi_masking.png']
                 + [f'{target_id}_best_periodic_scores_{m}.npy' for m in All_modes]):
    if os.path.isfile(out_path(filename)):
        os.remove(out_path(filename))
        removed_previous_outputs.append(filename)
for filename in os.listdir(out_folder):
    if filename.startswith('mplconfig_') and os.path.isdir(os.path.join(out_folder, filename)):
        shutil.rmtree(os.path.join(out_folder, filename), ignore_errors=True)
        removed_previous_outputs.append(filename)

# matplotlib writes its font cache into its config folder: keep it in a temporary folder inside out_folder
mpl_config_folder = tempfile.mkdtemp(prefix='mplconfig_', dir=out_folder)
os.environ["MPLCONFIGDIR"] = mpl_config_folder

import numpy as np
from astropy.table import Table, vstack
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, args.pipeline_folder)
import target_class
import search_pipeline as spip
import template_bank.template_module as tm
import auxiliary_functions as af
import utils as ut
import pipeline_parameters as pp
from catalog_functions import (find_koi_name, find_tce_match, period_relation, good_time_intervals, chance_coincidence_probabilities,
                               read_robovetter_output, vetting_summary, coincidence_story)  # 2026-12-08 versions (claude_work/catalog_overlap_functions.py)


# ----------------------------------------------------------------------------------------------------------------------
# FUNCTIONS
# ----------------------------------------------------------------------------------------------------------------------

def to_float(value):
    """
    Float from a catalog value that can be a string, '' or masked.

    :param value: catalog value
    :returns: float, np.nan if not convertible
    """
    if np.ma.is_masked(value):
        return np.nan
    try:
        value = float(value)
    except (ValueError, TypeError):
        return np.nan
    return value


def read_target_class_dict(file_path):
    """
    Reads the '<key> : <value>' text file written by KeplerTarget.print_dict_file (read only).

    :param file_path: path to <tid>_target_class_dict.txt
    :returns: dict of key -> value string
    """
    res = {}
    with open(file_path, 'r') as f:
        for line in f:
            if ' : ' in line:
                key, value = line.split(' : ', 1)
                res[key.strip()] = value.strip()
    return res


def get_main_search_whitening(conditioned_data_file):
    """
    Whitening filters of the main search from its conditioned data (format of KeplerLightCurve.save_conditioned_data).

    :param conditioned_data_file: path to <tid>_conditioned_data.npy of the main search
    :returns: wf_tds (n_quarters x support, the time-domain whitening filters), mean_total, support
    """
    conditioned_data = np.load(conditioned_data_file, allow_pickle=True)
    support = int(conditioned_data[0][10])
    mean_total = float(conditioned_data[0][13])
    n_quarters = len(conditioned_data[0]) // support
    wf_tds = np.array([np.array(conditioned_data[4][q * support:(q + 1) * support], dtype=float) for q in range(n_quarters)])
    return wf_tds, mean_total, support


def get_objects_to_mask(targ, koi_cum_rows, koi_dr25_rows, tce_rows, include_tces, t_min, t_max, duration_factor, nsigma,
                        min_widen_fraction=0., half_period_keys=()):
    """
    Transit times and mask widths of all the KOIs (and optionally all the TCEs) of the target.

    Every KOI is masked with the UNION of all the ephemerides available for it:
    - TTV times (and TDVs) of the pipeline TTV catalog, as in mask_koi_planet, if the KOI is in the pickle and in the TTV catalog;
    - the linear ephemeris of the pipeline KOI pickle, ALSO when the TTV times exist. Reason: for KIC 008313667
      (K01145.01) the TTV-catalog times are offset from the linear catalog ephemeris by a median of 3.3 h, more than the
      mask half-width (0.6 x 5.37 h); the trigger, which coincides 1:1 with this KOI (46/46 transits), was not masked by
      the TTV times in the previous run and stayed at the same score. Masking both makes sure that the KOI is masked
      whichever of the two is right. This target should be checked after the next run.
    - the linear ephemeris of the cumulative KOI table, widened on each side by nsigma times its timing uncertainty
      sqrt(sigma_t0^2 + (n sigma_P)^2) at cycle n (catalog errors koi_time0bk_err1/2, koi_period_err1/2); with nsigma=0
      (the default) there is no widening;
    - the linear ephemeris of the DR25 KOI table (no errors in this table).
    Every disposition is masked. TCEs use their linear DR25 ephemeris (no errors in the TCE table). Linear ephemerides
    cover [t_min, t_max] in both directions from the epoch (mask_koi_planet only goes forward from koi_time0bk).
    Every mask is widened on each side by max(nsigma x timing sigma, min_widen_fraction x duration) (the sigma is 0 except
    for the cumulative table; with min_widen_fraction=0 the widening is nsigma x sigma, as before).
    The objects in half_period_keys ((kind, name) pairs) are also masked half a period after every transit of every
    ephemeris (phase 0.5, secondary eclipse of a circular binary), with the same widths.

    :param targ: KeplerTarget with koi_dict, ttv_dict, is_koi
    :param koi_cum_rows: cumulative KOI table rows of this target (astropy Table)
    :param koi_dr25_rows: DR25 KOI table rows of this target (astropy Table)
    :param tce_rows: DR25 TCE table rows of this target (astropy Table)
    :param include_tces: whether to add the TCEs
    :param t_min: first time of the data, BKJD
    :param t_max: last time of the data, BKJD
    :param duration_factor: masked width = duration_factor * duration
    :param nsigma: widening of the cumulative-table linear ephemeris, in sigma of its timing uncertainty, per side
    :param min_widen_fraction: minimal widening of every mask per side, as a fraction of the duration
    :param half_period_keys: (kind, name) of the objects also masked at phase 0.5
    :returns: list of dicts with name, kind ('KOI' or 'TCE'), disposition, masked, reason, half_period_masked, sources
        (one dict per ephemeris: source, period, epoch, duration_hours, ttv, masked, reason, n_transits_masked,
        n_half_period_windows, max_timing_sigma_hours, max_widening_per_side_hours), transit_times, durations_days (all the
        sources together, phase-0.5 windows included; None if nothing is masked)
    """
    objects, by_name = [], {}
    half_period_keys = set(half_period_keys)

    def new_object(name, kind, disposition):
        obj = dict(name=name, kind=kind, disposition=disposition, sources=[], transit_times=[], durations_days=[],
                   half_period_masked=(kind, name) in half_period_keys)
        by_name[(kind, name)] = obj
        objects.append(obj)
        return obj

    def add_half_period(obj, src, transit_times, widths, period):
        # windows half a period after every transit (and before the first one), same widths
        if not obj['half_period_masked'] or not (np.isfinite(period) and period > 0) or len(transit_times) == 0:
            return
        half = np.concatenate([[transit_times[0] - period / 2], transit_times + period / 2])
        half_widths = np.concatenate([[widths[0]], widths])
        keep = (half >= t_min - period) & (half <= t_max + period)
        obj['transit_times'].append(half[keep])
        obj['durations_days'].append(half_widths[keep])
        src['n_half_period_windows'] = int(np.sum((half >= t_min) & (half <= t_max)))

    def add_linear(obj, source, period, epoch, duration_hours, sigma_period=0., sigma_epoch=0.):
        src = dict(source=source, period=period, epoch=epoch, duration_hours=duration_hours, ttv=False, masked=False, reason='',
                   n_transits_masked=0, n_half_period_windows=0, max_timing_sigma_hours=0., max_widening_per_side_hours=0.)
        if not (np.isfinite(period) and period > 0 and np.isfinite(epoch) and np.isfinite(duration_hours) and duration_hours > 0):
            src['reason'] = 'no usable period, epoch or duration'
            obj['sources'].append(src)
            return
        n = np.arange(np.ceil((t_min - epoch) / period), np.floor((t_max - epoch) / period) + 1)
        sigma_t = np.sqrt(sigma_epoch ** 2 + (n * sigma_period) ** 2)
        widen = np.maximum(nsigma * sigma_t, min_widen_fraction * duration_hours / 24.)
        widths = duration_hours / 24. * duration_factor + 2 * widen
        obj['transit_times'].append(epoch + n * period)
        obj['durations_days'].append(widths)
        src.update(masked=len(n) > 0, n_transits_masked=int(len(n)), max_timing_sigma_hours=float(np.max(sigma_t) * 24) if len(n) else 0.,
                   max_widening_per_side_hours=float(np.max(widen) * 24) if len(n) else 0.)
        add_half_period(obj, src, epoch + n * period, widths, period)
        obj['sources'].append(src)

    def catalog_sigma(row, column):
        errs = [abs(to_float(row[column + suffix])) for suffix in ('_err1', '_err2') if column + suffix in row.colnames]
        errs = [e for e in errs if np.isfinite(e)]
        return max(errs) if errs else 0.

    # KOIs of the pipeline pickle: TTV times (as mask_koi_planet) AND the linear ephemeris of the pickle
    pickle_names = [str(n) for n in targ.koi_dict['kepoi_name']] if targ.is_koi else []
    for i, koi_name in enumerate(pickle_names):
        obj = new_object(koi_name, 'KOI', str(targ.koi_dict['koi_disposition'][i]))
        period, epoch = to_float(targ.koi_dict['koi_period'][i]), to_float(targ.koi_dict['koi_time0bk'][i])
        duration_hours = to_float(targ.koi_dict['koi_duration'][i])
        if targ.ttv_dict is not None and 'T' in targ.ttv_dict and 'KOI' in targ.ttv_dict and np.isfinite(duration_hours):
            for j in range(len(targ.ttv_dict['KOI'])):
                if targ.ttv_dict['KOI'][j][0] == str(float(koi_name[1:])):
                    transit_times = np.array(targ.ttv_dict['T'][j], dtype=float)  # including TTVs
                    tdv = np.array(targ.ttv_dict['TDV'][j], dtype=float)
                    tdv[np.isnan(tdv)] = 0.
                    widths = np.ones(len(transit_times)) * duration_hours / 24. * duration_factor * (1. + tdv) + 2 * min_widen_fraction * duration_hours / 24.
                    obj['transit_times'].append(transit_times)
                    obj['durations_days'].append(widths)
                    src = dict(source='koi_pickle TTV times', period=period, epoch=epoch, duration_hours=duration_hours, ttv=True,
                               masked=True, reason='', n_transits_masked=int(np.sum((transit_times >= t_min) & (transit_times <= t_max))),
                               n_half_period_windows=0, max_timing_sigma_hours=0., max_widening_per_side_hours=min_widen_fraction * duration_hours)
                    add_half_period(obj, src, transit_times, widths, period)
                    obj['sources'].append(src)
                    break
        add_linear(obj, 'koi_pickle linear', period, epoch, duration_hours)

    # linear ephemerides of the cumulative table (with the timing uncertainty) and of the DR25 KOI table
    for rows, source in [(koi_cum_rows, 'cumulative table linear'), (koi_dr25_rows, 'DR25 KOI table linear')]:
        for row in rows:
            name = str(row['kepoi_name'])
            obj = by_name.get(('KOI', name)) or new_object(name, 'KOI', str(row['koi_disposition']))
            sigmas = (catalog_sigma(row, 'koi_period'), catalog_sigma(row, 'koi_time0bk')) if source.startswith('cumulative') else (0., 0.)
            add_linear(obj, source, to_float(row['koi_period']), to_float(row['koi_time0bk']), to_float(row['koi_duration']), *sigmas)

    if include_tces:
        for row in tce_rows:
            obj = new_object('TCE ' + str(int(row['tce_plnt_num'])), 'TCE', '')
            add_linear(obj, 'DR25 TCE table linear', to_float(row['tce_period']), to_float(row['tce_time0bk']), to_float(row['tce_duration']))

    for obj in objects:
        obj['masked'] = any(s['masked'] for s in obj['sources'])
        obj['reason'] = '' if obj['masked'] else 'no usable ephemeris'
        if obj['masked']:
            obj['transit_times'] = np.concatenate(obj['transit_times'])
            obj['durations_days'] = np.concatenate(obj['durations_days'])
        else:
            obj['transit_times'], obj['durations_days'] = None, None
    return objects


def condition_data_as_search(klc, main_wf_tds=None, main_mean_total=None):
    """
    Copy of KeplerLightCurve.condition_data with the default parameters of the search. If main_wf_tds is given, the PSD
    is not measured and the main-search whitening filters are used instead, rescaled by main_mean_total / klc.mean_total
    because the fluxes are in units of the mean flux of this run (the filter for relative flux is wf * mean_total, as in
    KeplerTarget.load_rel_wf_fds).

    :param klc: KeplerLightCurve with the masks already set
    :param main_wf_tds: None, or main-search time-domain whitening filters (n_quarters x support)
    :param main_mean_total: mean_total of the main search (needed with main_wf_tds)
    """
    klc.nperseg_psd = spip.Nperseg_psd
    klc.subtract_means(save_means=True, masks=None)
    klc.mask_flux_outliers(nsig=spip.Nsig_outliers_0, nsig_positive=spip.Nsig_outliers_0_pos, nsig_negative=spip.Nsig_outliers_0_neg,
                           nsig_clean=spip.Nsig_outliers_psd, detr_length_outliers=spip.Detr_length_outliers,
                           in_whitened_fluxes=False, modify_clean_masks=True)
    klc.subtract_means(save_means=True, masks=klc.masks)
    klc.normalize_by_means()
    klc.make_big_hole_masks(max_small_hole=spip.Max_small_hole, exclude_individual_points=True)
    klc.interpolate_fluxes(interpolate_clean_fluxes=True)
    klc.subtract_low_trends(nperseg=klc.nperseg_psd, save_low_trends=False)
    klc.fill_additional_outliers(nsig=spip.Nsig_outliers_0, nsig_positive=spip.Nsig_outliers_0_pos, nsig_negative=spip.Nsig_outliers_0_neg,
                                 nsig_clean=spip.Nsig_outliers_psd, detr_length_outliers=spip.Detr_length_outliers,
                                 in_whitened_fluxes=False, modify_clean_masks=True, interpolate_clean_fluxes=True)
    klc.prepare_for_psd(nperseg=klc.nperseg_psd, npsdsmin=spip.Npsdsmin, max_small_hole=spip.Max_small_hole)
    klc.pad_by_zeros()
    if main_wf_tds is None:
        klc.measure_psds(nperseg=klc.nperseg_psd, tukey_steps_len=spip.Tukey_steps_len_psd, reject_outliers=spip.Reject_outliers_psd)
    else:
        assert main_wf_tds.shape == (len(klc.quarters), klc.support), 'main-search whitening filters do not match this light curve'
        wf_tds = main_wf_tds * main_mean_total / klc.mean_total
        klc.wf_fds = [np.array(np.abs(np.fft.rfft(wf_td)), dtype=spip.Dtype_c) for wf_td in wf_tds]  # as in load_conditioned_data
        klc.wf_tds = np.array(wf_tds, dtype=spip.Dtype_r)
    klc.whiten_fluxes(whiten_clean_fluxes=True)
    klc.fill_additional_outliers(nsig=spip.Nsig_outliers_w, nsig_positive=spip.Nsig_outliers_w_pos, nsig_negative=spip.Nsig_outliers_w_neg,
                                 nsig_clean=spip.Nsig_outliers_psd, detr_length_outliers=spip.Detr_length_outliers,
                                 in_whitened_fluxes=True, modify_clean_masks=True, interpolate_clean_fluxes=True)
    klc.whiten_fluxes(whiten_clean_fluxes=True)
    klc.notch_fluxes(nsig=spip.Nsig_notch)
    klc.mask_flux_outliers(nsig=spip.Nsig_outliers_0, nsig_positive=spip.Nsig_outliers_0_pos, nsig_negative=spip.Nsig_outliers_0_neg,
                           nsig_clean=spip.Nsig_outliers_psd, detr_length_outliers=spip.Detr_length_outliers,
                           in_whitened_fluxes=False, modify_clean_masks=True)
    klc.make_big_hole_masks(max_small_hole=spip.Max_small_hole, exclude_individual_points=False)
    klc.inpaint_fluxes()
    klc.whiten_fluxes(whiten_clean_fluxes=True)
    klc.is_fluxes_conditioned = True


def select_chunk(periods_in_chunks, period):
    """
    The chunk whose period grid contains `period` (the grid period nearest to it). The chunks are disjoint grids, so a
    grid period belongs to exactly one chunk. utils.find_closest_chunk is not used: it assigns [chunk_i[0],
    chunk_{i+1}[0]] to chunk i, so a period equal to the first grid period of chunk i+1 is given to chunk i, where it is
    only in the safety-overlap bins, in which get_best_trigger does not accept a trigger (8 run-15 triggers are on
    such a boundary).

    :param periods_in_chunks: list of 1d arrays, the period chunks (without the safety overlap)
    :param period: period, days
    :returns: chunk index, dict with chunk_index, chunk_period_range, nearest_grid_period, offset_grid_steps (period -
        nearest grid period, in grid steps; 0 for a main-search period), index_in_chunk, n_periods_in_chunk,
        find_closest_chunk_index (for comparison)
    """
    lengths = np.array([len(c) for c in periods_in_chunks])
    all_periods = np.concatenate(periods_in_chunks)
    owner = np.repeat(np.arange(len(periods_in_chunks)), lengths)
    j = int(np.argmin(np.abs(all_periods - period)))
    step = all_periods[j + 1] - all_periods[j] if j + 1 < len(all_periods) else all_periods[j] - all_periods[j - 1]
    k = int(owner[j])
    closest = ut.find_closest_chunk(periods_in_chunks, period, overlap_bins=0)
    return k, {'chunk_index': k, 'chunk_period_range': [float(periods_in_chunks[k][0]), float(periods_in_chunks[k][-1])],
               'nearest_grid_period': float(all_periods[j]), 'offset_grid_steps': float((period - all_periods[j]) / step),
               'index_in_chunk': int(j - np.sum(lengths[:k])), 'n_periods_in_chunk': int(lengths[k]),
               'find_closest_chunk_index': None if closest is None else int(closest[1])}


def stats_at_ephemeris(klc, period, ftt, log_baseline_int_score_rate, template_main):
    """
    Values of the periodicity search of klc (one chunk, arrays not deleted) at the grid point nearest to (period, ftt):
    - stat: the template-marginalized statistic after the MES veto (the veto zeroes the vetoed points, as in the search),
      and the gaussianized one;
    - stat_main_template: the statistic of the MAIN-SEARCH template there, before the marginalization
      (statistics_periodic[period, template, phase], a signed SNR; negative = dip), and stat_main_template_snr2 = its square
      if negative, else 0 (the marginalization keeps only dips). This is the value at the main-search ephemeris AND
      template: the user's requirement (2026-12-07) is that the main-search template is used there, and the templates
      are maximized over only for the best trigger of the mini-search;
    - whether the point was vetoed, the integral score at this point (get_integral_score_at_max, as for the best trigger;
      can be inflated by a neighbouring peak when this point is not a peak: use stat), and, for information,
      best_template_here (get_best_template_index with the prior, as for the best trigger).

    :param klc: KeplerLightCurve after search_periodicity_over_chunks(..., delete_mes=False, save_veto_masks=True)
    :param period: period, days
    :param ftt: first transit time, BKJD
    :param log_baseline_int_score_rate: as in the search
    :param template_main: template index of the main-search trigger
    :returns: dict
    """
    n_overlap = klc.period_overlap_bins
    pi = int(np.argmin(np.abs(klc.periods - period)))
    phases_abs = klc.tmin + klc._phases
    hi = int(np.argmin(np.abs(phases_abs - ftt)))
    stat = float(klc.stats_periodic_mar_temp[pi, hi])
    veto_masks = getattr(klc, 'veto_mes_masks', None)
    res = {'searched': True, 'grid_period': float(klc.periods[pi]), 'period_offset_days': float(klc.periods[pi] - period),
           'grid_ftt': float(phases_abs[hi]), 'ftt_offset_days': float(phases_abs[hi] - ftt),
           'in_nominal_chunk_grid': bool(n_overlap <= pi < len(klc.periods) - n_overlap),
           'stat': stat, 'gauss_stat': float(klc.stats_gaussianized_periodic_mar_temp[pi, hi]),
           'vetoed': bool(veto_masks is not None and not veto_masks[pi, hi]), 'int_score': np.nan, 'best_template_here': None,
           'template_main': int(template_main), 'stat_main_template': np.nan, 'stat_main_template_snr2': np.nan}
    if getattr(klc, 'statistics_periodic', None) is not None:
        s = float(klc.statistics_periodic[pi, int(template_main), hi])
        res['stat_main_template'] = s
        res['stat_main_template_snr2'] = s ** 2 if np.isfinite(s) and s < 0 else (0. if np.isfinite(s) else np.nan)
    if np.isfinite(stat) and stat != 0:
        res['int_score'] = float(klc.get_integral_score_at_max(per_ind_max=pi, phase_ind_max=hi, gaussianized=False, use_occurrence_rate=True,
                                                               log_baseline_integral_score_rate=log_baseline_int_score_rate))
        res['best_template_here'] = int(klc.get_best_template_index(with_prior=True, in_gaussianized=False, ind_period=pi, ind_phase=hi,
                                                                    period=float(klc.periods[pi])))
    return res


def search_object_period(targ, period, problem_description):
    """
    CHANGED 2026-12-07 (user: no chunk selection, the periodicity search of the pipeline at one period).
    Best trigger at ONE period with the periodicity search of the pipeline: target_class.search_periodicity_over_chunks (as
    in run_periodicity_search) with a single "chunk" = make_periods_array(p_min=period, p_max=period) (the grid function of
    the pipeline; it returns the period and the next grid period), to which the search adds its safety bins
    (P_bins_overlap on each side, needed for the integral score). Everything else is the pipeline's: the possible-transits
    check, get_best_trigger with the MES veto (non-gaussianized and gaussianized), make_best_periodic_scores, delete_mes.
    The result is read from best_candidates_concat as find_best_trigger_from_per_chunks does (non-gaussianized entry), so
    the best trigger of targ (best_per, ...) is not changed. Used to look for the secondary eclipse of an FP object at its
    own period after its primary is masked. Run on a klc whose single-event search is done.

    :param targ: KeplerTarget with klc after detect_single_transits, connect_quarters, interleave_shifts, and the search
        parameters set (duty_cycle, log_baseline_int_score_rate)
    :param period: period of the object, days
    :param problem_description: prefix of the lines written to the problems file
    :returns: dict with best_stat, best_period, best_ftt, best_template, best_int_score, best_gauss_stat (nan / None if no
        trigger), periods_searched (the nominal grid, without the safety bins), failures (text of the possible-transits check)
    """
    periods = np.array(ut.make_periods_array(p_min=period, p_max=period, duty_cycle=targ.duty_cycle, t_mission=targ.klc.t_mission))
    best_candidates_concat, failures = targ.search_periodicity_over_chunks(
        period_chunks=[periods], force_interleave_shifts=False,
        min_required_nonzero_transits_number=spip.Min_required_nonzero_transits_number,
        min_required_nonzero_transits_fraction=spip.Min_required_nonzero_transits_fraction,
        overlap_period_bins=spip.P_bins_overlap, report_exceptions=True, problem_description=problem_description,
        return_failures=True, save_veto_masks=False, delete_full_stats=True, delete_mes=True, print_no_trigger_found=True)
    res = {'periods_searched': [float(p) for p in periods], 'failures': failures, 'best_stat': np.nan, 'best_period': np.nan,
           'best_ftt': np.nan, 'best_template': None, 'best_int_score': np.nan, 'best_gauss_stat': np.nan}
    if len(best_candidates_concat) > 0:
        best, ig = best_candidates_concat[0], 0  # ig = 0: the non-gaussianized best trigger
        res.update(best_stat=float(best[spip.Best_per_results_index_stats][ig]), best_period=float(best[spip.Best_per_results_index_per][ig]),
                   best_ftt=float(best[spip.Best_per_results_index_ftt][ig]), best_int_score=float(best[spip.Best_per_results_index_best_integral][ig]),
                   best_gauss_stat=float(best[spip.Best_per_results_index_stats_gauss][ig]))
        template = best[spip.Best_per_results_index_template][ig]
        res['best_template'] = int(template) if np.isfinite(res['best_period']) and np.isfinite(template) else None
    elif not failures:
        res['failures'] = 'no result (exception, see the problems file)'
    return res


def get_binwid(temp_dur_days, dt, min_binwid_to_dt=0.2, min_part_duration=0.2, max_binwid_to_dt=5., max_part_duration=0.2):
    """
    Bin width of plotting_functions.get_binwid with the arguments used in plot_folded_whitened_flux.

    :param temp_dur_days: template duration, days
    :param dt: cadence, days
    :returns: bin width, days
    """
    binwid = max(dt, min_binwid_to_dt * dt, temp_dur_days * min_part_duration)
    return min(binwid, max_binwid_to_dt * dt, temp_dur_days * max_part_duration)


def fold_and_bin_whitened(times, fluxes, masks, period, ftt, binwid, dur_avoid_days):
    """
    Folds the good points on the period around ftt and bins them (odd number of bins, central bin centred at phase 0).
    One per-point standard deviation is measured from the points farther than dur_avoid_days / 2 from the transit, and the
    error of a bin is that divided by sqrt(number of points). Copied from KOI_coincidence_ephemerides_debug.ipynb.

    :param times: list over quarters of 1d arrays of times without nans, days
    :param fluxes: list over quarters of 1d arrays of whitened fluxes (klc.whitened_fluxes_td)
    :param masks: list over quarters of 1d bool arrays, True = good point (klc.big_hole_masks)
    :param period: folding period, days
    :param ftt: time of one transit, days
    :param binwid: bin width, days
    :param dur_avoid_days: width of the region around the transit excluded from the noise measurement, days
    :returns: dict with fold_phase, fold_flux, bins_phase, bins_flux, bins_err, bins_counts, sigma_point
    """
    t = np.concatenate([times[q][masks[q]] for q in range(len(times))])
    f = np.concatenate([fluxes[q][masks[q]] for q in range(len(times))])
    fold_phase = (t - ftt + period / 2) % period - period / 2
    n_half = int(np.ceil(period / 2 / binwid - 0.5))
    bins_phase = np.arange(-n_half, n_half + 1) * binwid
    inds = np.clip(np.round(fold_phase / binwid).astype(int) + n_half, 0, len(bins_phase) - 1)
    bins_counts = np.bincount(inds, minlength=len(bins_phase))
    sums = np.bincount(inds, weights=f, minlength=len(bins_phase))
    bins_flux = np.full(len(bins_phase), np.nan)
    bins_flux[bins_counts > 0] = sums[bins_counts > 0] / bins_counts[bins_counts > 0]
    sigma_point = np.std(f[np.abs(fold_phase) > dur_avoid_days / 2], ddof=1)
    bins_err = np.full(len(bins_phase), np.nan)
    bins_err[bins_counts > 0] = sigma_point / np.sqrt(bins_counts[bins_counts > 0])
    return {'fold_phase': fold_phase, 'fold_flux': f, 'bins_phase': bins_phase, 'bins_flux': bins_flux, 'bins_err': bins_err,
            'bins_counts': bins_counts, 'sigma_point': sigma_point}


def get_fold_panel(klc, whitened_templates_td, period, ftt, temp, zoom_wing):
    """
    Folded whitened flux at (period, ftt) and the average whitened template scaled as in plot_folded_whitened_flux
    (amplitude = mean of summed_stats_raw / summed_vars over the transits with nonzero variance). Only the part within
    zoom_wing of the transit is kept.

    :param klc: KeplerLightCurve after the single-event search (times, whitened_fluxes_td, big_hole_masks, interleaved stats)
    :param whitened_templates_td: klc.whitened_templates_td (kept before delete_irrelevant)
    :param period: folding period, days
    :param ftt: first transit time, BKJD
    :param temp: template index
    :param zoom_wing: half-width of the kept window, days
    :returns: dict with the zoomed fold, template_time, template_flux, binwid, snr_single_template (sum of summed stats
        over sqrt of sum of summed variances of this template, not template-marginalized), n_transits_nonzero, and the
        ephemeris and template of the fold (period, ftt, template)
    """
    _, _, stats_raw, stat_vars, _, _ = klc.get_summed_values(first_transit_time=ftt, period=period, template=temp, return_results=True)
    nonzero = stat_vars > 0
    ampl = np.nanmean(stats_raw[nonzero] / stat_vars[nonzero]) if np.any(nonzero) else np.nan
    snr = np.sum(stats_raw[nonzero]) / np.sum(stat_vars[nonzero]) ** 0.5 if np.any(nonzero) else np.nan
    n_time_templ = int(np.round(period / klc.dt_days))
    temp_flux, temp_time = af.get_average_whitened_template(whitened_templates_td=whitened_templates_td, temp_number=temp,
                                                            n_time_templ=n_time_templ, dt_days=klc.dt_days,
                                                            indices_of_templates=klc.indices_of_templates)
    binwid = get_binwid(temp_dur_days=tm.Durations[temp], dt=klc.dt_days)
    fold = fold_and_bin_whitened(times=klc.times, fluxes=klc.whitened_fluxes_td, masks=klc.big_hole_masks, period=period, ftt=ftt,
                                 binwid=binwid, dur_avoid_days=2 * klc.nperseg_psd * klc.dt_days)
    in_fold, in_bins, in_temp = (np.abs(fold['fold_phase']) <= zoom_wing), (np.abs(fold['bins_phase']) <= zoom_wing), (np.abs(temp_time) <= zoom_wing)
    return {'fold_phase': fold['fold_phase'][in_fold], 'fold_flux': fold['fold_flux'][in_fold], 'bins_phase': fold['bins_phase'][in_bins],
            'bins_flux': fold['bins_flux'][in_bins], 'bins_err': fold['bins_err'][in_bins], 'template_time': temp_time[in_temp],
            'template_flux': temp_flux[in_temp] * ampl, 'binwid': binwid, 'snr_single_template': float(snr),
            'n_transits_nonzero': int(np.sum(nonzero)), 'period': float(period), 'ftt': float(ftt), 'template': int(temp)}


def object_label(kind, entry):
    """
    Display name of a find_koi_name / find_tce_match entry: the KOI name, or 'TCE n'.
    """
    return entry['kepoi_name'] if kind == 'koi' else 'TCE {}'.format(entry['tce_plnt_num'])


def get_coverage(trigger_duration):
    """
    NEW 2026-12-08. Data coverage of good_time_intervals for a trigger duration: the distance-to-hole rule of the
    pipeline on the light curve as loaded (raw_light_curve, set when the light curve is first loaded, before any
    masking), or the observed quarters if the light curve was not loaded. Cached per level and duration.

    :param trigger_duration: trigger (template) duration, days
    :returns: dict of good_time_intervals
    """
    level = 'light_curve' if raw_light_curve is not None else 'quarters'
    key = (level, round(float(trigger_duration), 8))
    if key not in coverage_cache:
        if level == 'light_curve':
            coverage_cache[key] = good_time_intervals(trigger_duration, times=raw_light_curve['times'], big_hole_masks=raw_light_curve['big_hole_masks'])
        else:
            coverage_cache[key] = good_time_intervals(trigger_duration, target_id=target_id, data_location=args.data_location)
    return coverage_cache[key]


def get_coincidences(period, ftt, temp, int_score, koi_match_table, tce_match_table):
    """
    CHANGED 2026-12-08: find_koi_name / find_tce_match return a dict of dicts (categories, period relations), kept here in
    full; the chance probabilities come from chance_coincidence_probabilities, and every object gets its coincidence story.
    Coincidence of a trigger with every KOI (find_koi_name) and every DR25 TCE (find_tce_match) of the target, with the
    arguments of create_jobs_koi_tce_coincidence.py (find_harmonics_if_not_found, exact observed windows, catalog
    durations, trigger duration = template duration, mes_search = sqrt(integral score)), plus period_relation_kmax =
    --harmonic_kmax; tolerance (trigger duration + object duration) / 2.

    :param period: trigger period, days
    :param ftt: trigger first transit time, BKJD
    :param temp: trigger template index
    :param int_score: trigger integral score (for the long-period MES fallback)
    :param koi_match_table: KOI rows of the target (DR25 KOI table + cumulative-only KOIs), with target_id
    :param tce_match_table: TCE rows of the target (TCE table columns, with target_id, linked_kepoi_name,
        linked_koi_disposition, not_koi_reason)
    :returns: dict with
        koi, tce: the whole dicts returned by find_koi_name / find_tce_match (None if the target has no KOI / TCE, or on an
            error);
        koi_match, tce_match: name of THE match ('TCE n' for TCEs), None if none; koi_match_direct, tce_match_direct;
        total: predicted trigger transits in the observed quarters (find_koi_name);
        n_union: trigger transits coinciding with at least one KOI or TCE (find_koi_name rules, predicted transits);
        chance: the dict of chance_coincidence_probabilities for the chance objects (every KOI, every TCE that is not
            the ephemeris of a KOI), None on an error (chance_error);
        p_chance_total, n_total_coincident, n_with_data: from chance['total'] (trigger transits with data that coincide
            with at least one chance object, and its chance probability);
        stories: object name -> coincidence story (coincidence_story);
        errors: texts of ValueErrors (several matches tied with exactly equal RMS)
    """
    trigger_duration = tm.Durations[int(temp)]
    mes_search = float(int_score) ** 0.5 if np.isfinite(int_score) and int_score > 0 else None
    kwargs = dict(find_harmonics_if_not_found=True, get_exact_observed_windows=True, data_location=args.data_location,
                  error_if_not_found=False, trigger_duration=trigger_duration, mes_search=mes_search,
                  period_relation_kmax=args.harmonic_kmax)
    res = {'koi': None, 'tce': None, 'koi_match': None, 'tce_match': None, 'koi_match_direct': None, 'tce_match_direct': None,
           'total': None, 'n_union': 0, 'chance': None, 'chance_error': None, 'p_chance_total': np.nan, 'n_total_coincident': None,
           'n_with_data': None, 'stories': {}, 'errors': []}
    union = set()
    entries = {}  # chance-object name -> find_koi_name / find_tce_match entry
    for kind, tab in [('koi', koi_match_table), ('tce', tce_match_table)]:
        if tab is None or len(tab) == 0:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if kind == 'koi':
                    r = find_koi_name(target_id=target_id, period=period, ftt=ftt, koi_table=tab, use_koi_duration=True, **kwargs)
                else:
                    r = find_tce_match(target_id=target_id, period=period, ftt=ftt, tce_table=tab, use_tce_duration=True, **kwargs)
        except ValueError as exc:  # several winners with exactly equal RMS
            res['errors'].append(f'{kind}: {exc}')
            continue
        res[kind] = r
        if r['n_trigger_transits'] is not None:
            res['total'] = r['n_trigger_transits']
        if r['match'] is not None:
            res[kind + '_match'] = object_label(kind, r['match'])
            res[kind + '_match_direct'] = r['match']['is_direct']
        for e in r['all_objects'].values():
            union.update(e['coincident_trigger_cycles'])
            entries[object_label(kind, e)] = e
    res['n_union'] = len(union)
    # chance probabilities: all the chance objects together (a TCE that is the ephemeris of a KOI is not one of them)
    if chance_objects:
        try:
            coverage = get_coverage(trigger_duration)
            p_max = min((coverage['t_end'] - coverage['t_start']) / 2, pp.P_max_search)  # as p_max of the search (t_mission / 2)
            chance = chance_coincidence_probabilities(period, ftt, trigger_duration, chance_objects, coverage,
                                                      period_range=(pp.P_min_search, p_max), points_per_window=args.chance_points_per_window)
            res['chance'] = chance
            if chance['total'] is not None:
                res['p_chance_total'] = chance['total']['p_chance']
                res['n_total_coincident'] = chance['total']['n_coincident']
            res['n_with_data'] = chance['n_with_data']
        except Exception:
            res['chance_error'] = traceback.format_exc(limit=3)
    for obj in chance_objects:
        name = obj['name']
        chance_entry = res['chance']['objects'].get(name) if res['chance'] is not None else None
        res['stories'][name] = coincidence_story(name, entries.get(name), chance_entry, vetting_of.get(name), period)
    return res


def json_safe(obj):
    """
    Converts numpy types, arrays and nans to json-serializable python objects (nan -> None).

    :param obj: object
    :returns: json-serializable object
    """
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.str_):
        return str(obj)
    return obj


# ----------------------------------------------------------------------------------------------------------------------
# INPUTS (read only)
# ----------------------------------------------------------------------------------------------------------------------
t_start = datetime.datetime.now()
info = {'target_id': target_id, 'arguments': vars(args), 'started': str(t_start), 'removed_previous_outputs': removed_previous_outputs}
try:
    data_folder = os.path.join(args.data_location, target_id[:4], target_id)
    assert os.path.isdir(data_folder) and any(f.endswith('.fits') or f.endswith('.json.gz') for f in os.listdir(data_folder)), \
        f'no light curve files in {data_folder}; the pipeline would try to download them, stopping'

    # main-search trigger (do not use best_g_*: they are the best trigger in the gaussianized sense)
    main_dict = read_target_class_dict(os.path.join(main_output_folder, target_id + '_target_class_dict.txt'))
    main_conditioned_data_file = os.path.join(main_output_folder, target_id + '_conditioned_data.npy')
    main_connected_stats_file = os.path.join(main_output_folder, target_id + '_connected_stats.npy')

    # a star re-searched after its trigger line was appended to the list: if the last search did not cross the threshold,
    # run_main_search (clean_output_directory) deleted its conditioned data and connected stats -> skip it, exit 0
    is_threshold_crossing = main_dict['is_threshold_crossing'].strip()
    assert is_threshold_crossing in ('True', 'False'), f'is_threshold_crossing = {is_threshold_crossing!r} in the main-search dict'
    missing_main_files = [os.path.basename(f) for f in [main_conditioned_data_file, main_connected_stats_file] if not os.path.isfile(f)]
    info['main_search_dict'] = {key: (main_dict[key].strip() if key.startswith('is_') else int(main_dict[key]) if key == 'best_temp' else to_float(main_dict[key]))
                                for key in ['best_int_score', 'best_stat', 'best_per', 'best_ftt', 'best_temp', 'best_gauss_stat',
                                            'is_threshold_crossing', 'is_threshold_g_crossing']}
    info['missing_main_search_files'] = missing_main_files
    if is_threshold_crossing == 'False' and len(missing_main_files) > 0:
        info['status'] = 'skipped: not threshold-crossing in the last main search (re-searched; conditioned data and connected stats were deleted)'
        info['finished'] = str(datetime.datetime.now())
        with open(out_path(f'{target_id}_anti_coincidence_info.json'), 'w') as f:
            json.dump(json_safe(info), f, indent=1)
        sys.exit(0)  # SystemExit is not caught by "except Exception" below; "finally" still removes the matplotlib folder
    if is_threshold_crossing == 'False' or len(missing_main_files) > 0:
        raise RuntimeError(f'inconsistent main search: is_threshold_crossing = {is_threshold_crossing}, missing files: {missing_main_files}')
    main_trigger = {key: to_float(main_dict[key]) for key in ['best_int_score', 'best_stat', 'best_per', 'best_ftt', 'best_gauss_stat']}
    main_trigger['best_temp'] = int(main_dict['best_temp'])
    # informative only: index among the SEARCHED chunks of the main search, not an index of periods_in_chunks
    main_trigger['best_best_candidates_concat_index'] = int(main_dict['best_best_candidates_concat_index'])
    main_search_settings = {key: to_float(main_dict[key]) for key in ['p_min', 'p_max', 'per_phases_per_chunk', 'duty_cycle',
                                                                      'log_baseline_int_score_rate', 'baseline_rate_period']}
    assert np.isclose(main_trigger['best_per'], args.period, rtol=0, atol=args.ephemeris_atol) and \
        np.isclose(main_trigger['best_ftt'], args.ftt, rtol=0, atol=args.ephemeris_atol), \
        f"--period {args.period}, --ftt {args.ftt} do not match best_per {main_trigger['best_per']}, best_ftt {main_trigger['best_ftt']} of the main search"
    period_0, ftt_0, temp_0 = main_trigger['best_per'], main_trigger['best_ftt'], main_trigger['best_temp']

    # catalogs, rows of this target only
    def target_rows(file):
        tab = Table.read(file, comment='#', format='ascii.csv')
        return tab[np.array([str(k).rjust(9, '0') for k in tab['kepid']]) == target_id]
    koi_cum_rows, koi_dr25_rows, tce_rows = target_rows(args.koi_table_file), target_rows(args.koi_dr25_table_file), target_rows(args.tce_table_file)

    # KOI table of the coincidences, as in create_jobs_koi_tce_coincidence.py: DR25 KOIs + cumulative KOIs not in DR25
    koi_columns = ['kepid', 'kepoi_name', 'koi_disposition', 'koi_period', 'koi_time0bk', 'koi_duration', 'koi_depth', 'koi_max_mult_ev',
                   'koi_max_sngle_ev', 'koi_tce_plnt_num', 'koi_tce_delivname']
    part_dr25 = Table({c: list(koi_dr25_rows[c]) for c in koi_columns}) if len(koi_dr25_rows) else None
    cum_only = koi_cum_rows[~np.isin(np.asarray(koi_cum_rows['kepoi_name']).astype(str), np.asarray(koi_dr25_rows['kepoi_name']).astype(str))]
    part_cum = Table({c: list(cum_only[c]) for c in koi_columns}) if len(cum_only) else None
    koi_parts = []
    for part, provenance in [(part_dr25, 'DR25 KOI table'), (part_cum, 'cumulative table only')]:
        if part is not None:
            for c in ['kepoi_name', 'koi_disposition', 'koi_tce_delivname']:
                part[c] = np.asarray(part[c]).astype(str)
            for c in ['koi_period', 'koi_time0bk', 'koi_duration', 'koi_depth', 'koi_max_mult_ev', 'koi_max_sngle_ev', 'koi_tce_plnt_num']:
                part[c] = np.array([to_float(v) for v in part[c]])
            part['provenance'] = provenance
            koi_parts.append(part)
    koi_match_table = vstack(koi_parts) if koi_parts else None
    if koi_match_table is not None:
        koi_match_table['target_id'] = target_id

    koi_info = [] if koi_match_table is None else [
        {key: (str(row[key]) if key in ('kepoi_name', 'koi_disposition', 'provenance', 'koi_tce_delivname') else to_float(row[key]))
         for key in ['kepoi_name', 'koi_disposition', 'provenance', 'koi_period', 'koi_time0bk', 'koi_duration', 'koi_depth',
                     'koi_max_mult_ev', 'koi_max_sngle_ev', 'koi_tce_plnt_num', 'koi_tce_delivname']} for row in koi_match_table]
    # TCE -> KOI: ephemeris correspondence (the TCE ephemeris matches a KOI 1:1, find_koi_name with the TCE as trigger)
    # and the DR25 link (koi_tce_delivname = q1_q17_dr25_tce, koi_tce_plnt_num). They can disagree, e.g. KIC 006864885
    # and 003858804, where the DR25 link of TCE 1 points to the KOI whose ephemeris is that of TCE 2 (EB secondary).
    tce_info = []
    for row in tce_rows:
        t = {key: to_float(row[key]) for key in ['tce_plnt_num', 'tce_period', 'tce_time0bk', 'tce_duration', 'tce_depth',
                                                 'tce_max_mult_ev', 'tce_max_sngle_ev', 'tce_rogue_flag'] if key in row.colnames}
        t['name'] = 'TCE ' + str(int(t['tce_plnt_num']))
        t['dr25_linked_koi'] = None
        t['ephemeris_koi'] = None
        if koi_match_table is not None:
            linked = [str(k['kepoi_name']) for k in koi_match_table if k['koi_tce_delivname'] == 'q1_q17_dr25_tce'
                      and np.isfinite(k['koi_tce_plnt_num']) and int(k['koi_tce_plnt_num']) == int(t['tce_plnt_num'])]
            t['dr25_linked_koi'] = linked[0] if linked else None
            if np.isfinite(t['tce_period']) and t['tce_period'] > 0 and np.isfinite(t['tce_time0bk']):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    try:
                        m = find_koi_name(target_id=target_id, period=t['tce_period'], ftt=t['tce_time0bk'], koi_table=koi_match_table,
                                          find_harmonics_if_not_found=False, get_exact_observed_windows=True, data_location=args.data_location,
                                          error_if_not_found=False, use_koi_duration=True,
                                          trigger_duration=t['tce_duration'] / 24 if np.isfinite(t['tce_duration']) and t['tce_duration'] > 0 else None)['match']
                    except ValueError:
                        m = None
                t['ephemeris_koi'] = m['kepoi_name'] if (m is not None and m['is_direct']) else None  # 1:1 match only, as before
        tce_info.append(t)

    # FP objects (all_kois_tces_half, all_kois_tces_secondaries, warnings): FALSE POSITIVE KOIs (disposition of the cumulative
    # table, of the DR25 KOI table if the KOI is not in the cumulative table) and the TCEs that are neither the ephemeris of
    # nor DR25-linked to a CANDIDATE or CONFIRMED KOI (TCEs never promoted to KOIs included)
    koi_disposition = {str(r['kepoi_name']): str(r['koi_disposition']).strip().upper() for r in koi_dr25_rows}
    koi_disposition.update({str(r['kepoi_name']): str(r['koi_disposition']).strip().upper() for r in koi_cum_rows})
    fp_kois = sorted(n for n, d in koi_disposition.items() if d == 'FALSE POSITIVE')
    non_fp_kois = {n for n, d in koi_disposition.items() if d in ('CANDIDATE', 'CONFIRMED')}
    fp_tces = [t['name'] for t in tce_info if t['ephemeris_koi'] not in non_fp_kois and t['dr25_linked_koi'] not in non_fp_kois]
    fp_object_keys = [('KOI', n) for n in fp_kois] + [('TCE', n) for n in fp_tces]
    for k in koi_info:
        k['disposition_used'] = koi_disposition.get(k['kepoi_name'], k['koi_disposition'])
        k['is_fp_object'] = ('KOI', k['kepoi_name']) in fp_object_keys
    for t in tce_info:
        t['is_fp_object'] = ('TCE', t['name']) in fp_object_keys

    # NEW 2026-12-08: vetting in plain words. KOIs: cumulative KOI table (disposition, major flags koi_fpflag_*, minor flags
    # koi_comment, koi_score, koi_pdisposition); a KOI that is only in the DR25 KOI table gets its disposition only. TCEs:
    # DR25 robovetter output (score, PC/FP, major and minor flags), and whether and how it is linked to a KOI.
    cum_by_name = {str(r['kepoi_name']): r for r in koi_cum_rows}
    vetting_of = {}
    for k in koi_info:
        r = cum_by_name.get(k['kepoi_name'])
        if r is not None:
            flags = {key: (int(to_float(r['koi_fpflag_' + key])) if np.isfinite(to_float(r['koi_fpflag_' + key])) else None)
                     for key in ('nt', 'ss', 'co', 'ec')}
            comment = None if np.ma.is_masked(r['koi_comment']) else str(r['koi_comment'])
            vetting_of[k['kepoi_name']] = vetting_summary(str(r['koi_disposition']), flags=flags, comment=comment, score=to_float(r['koi_score']),
                                                          pdisposition=None if np.ma.is_masked(r['koi_pdisposition']) else str(r['koi_pdisposition']),
                                                          source='cumulative KOI table')
        else:
            vetting_of[k['kepoi_name']] = vetting_summary(k['koi_disposition'], source='DR25 KOI table (not in the cumulative table)')
        k['vetting'] = vetting_of[k['kepoi_name']]
    assert os.path.isfile(args.robovetter_file), f'robovetter output {args.robovetter_file} not found'
    robovetter = read_robovetter_output(args.robovetter_file)
    for t in tce_info:
        rv = robovetter.get((target_id, int(t['tce_plnt_num']))) if np.isfinite(t['tce_plnt_num']) else None
        koi = t['dr25_linked_koi'] or t['ephemeris_koi']
        if rv is not None:
            v = vetting_summary(rv['disposition'], flags=rv, comment=rv['comment'], score=rv['score'], source='DR25 robovetter output')
        else:
            v = vetting_summary('', source='not in the DR25 robovetter output')
            if t.get('tce_rogue_flag') == 1:  # the 1498 rogue TCEs of DR25 are not in the robovetter output
                v['short'], v['explanation'] = 'rogue TCE, not robovetted', 'A rogue TCE (tce_rogue_flag = 1): not vetted by the DR25 robovetter.'
            else:
                v['short'], v['explanation'] = 'not in the DR25 robovetter output', 'This TCE is not in the DR25 robovetter output file.'
        if koi is None:
            rogue = t.get('tce_rogue_flag') == 1
            v['short'] = ('not a KOI (rogue TCE)' if rogue and rv is not None else 'not a KOI') + ('; ' + v['short'] if v['short'] else '')
            v['explanation'] = ('This TCE was not made a KOI{}.'.format(' (a rogue TCE, tce_rogue_flag = 1: not vetted into a KOI)' if rogue else '')
                                + (' The DR25 robovetter calls it a planet candidate, '
                                'so it was not promoted for another reason (not in the catalogs).' if rv is not None and rv['disposition'] == 'PC' else '')
                                + (' ' + v['explanation'] if v['explanation'] else ''))
        else:
            v['short'] = 'KOI {} ({}); DR25 robovetter: {}'.format(koi, koi_disposition.get(koi, '?').lower(), v['short'])
            v['explanation'] = 'This TCE is {} (KOI disposition: {}). DR25 robovetter: {}'.format(
                koi, koi_disposition.get(koi, '?').lower(), v['explanation'] or 'no flag.')
        v['linked_koi'] = koi
        vetting_of[t['name']] = v
        t['vetting'] = v

    # NEW 2026-12-08: objects of the chance probabilities: every KOI with an ephemeris and every TCE that is not the
    # ephemeris of a KOI (a TCE that is a KOI's ephemeris is the same object, counted once as the KOI). With
    # --chance_include_secondaries the FP objects also have transits at phase 0.5.
    chance_objects = []
    for k in koi_info:
        chance_objects.append(dict(name=k['kepoi_name'], period=k['koi_period'], epoch=k['koi_time0bk'], duration=k['koi_duration'] / 24,
                                   secondary_phase=0.5 if args.chance_include_secondaries and k['is_fp_object'] else None))
    for t in tce_info:
        if t['ephemeris_koi'] is None:
            chance_objects.append(dict(name=t['name'], period=t['tce_period'], epoch=t['tce_time0bk'], duration=t['tce_duration'] / 24,
                                       secondary_phase=0.5 if args.chance_include_secondaries and t['is_fp_object'] else None))
    info['chance_objects'] = chance_objects
    raw_light_curve = None  # times and big-hole masks of the light curve as loaded (before masking), set in the first mode
    coverage_cache = {}

    # TCE table of the coincidences (find_tce_match), with the KOI link of every TCE as in create_jobs_koi_tce_coincidence.py
    # (DR25 link first, then the ephemeris link); the links are not used in the ranking, they are reported
    if len(tce_rows):
        tce_match_table = Table({c: list(tce_rows[c]) for c in ['tce_plnt_num', 'tce_period', 'tce_time0bk', 'tce_duration', 'tce_max_mult_ev']
                                 + [c for c in ['tce_nkoi', 'tce_rogue_flag'] if c in tce_rows.colnames]})
        tce_match_table['target_id'] = target_id
        links = [t['dr25_linked_koi'] or t['ephemeris_koi'] or '' for t in tce_info]
        tce_match_table['linked_kepoi_name'] = np.array(links, dtype='U20')
        tce_match_table['linked_koi_disposition'] = np.array([koi_disposition.get(n, 'NOT KOI') if n else 'NOT KOI' for n in links], dtype='U20')
        tce_match_table['not_koi_reason'] = np.array(['' if n else ('rogue TCE (tce_rogue_flag=1)' if t.get('tce_rogue_flag') == 1
                                                                    else 'not a KOI; reason not in TCE table') for n, t in zip(links, tce_info)], dtype='U60')
    else:
        tce_match_table = None

    zoom_wing = 1.5 * 128 * 0.02  # days, Zoom_wing_folded_plots of plotting_parameters.py

    # coincidences of the main-search trigger with every KOI and TCE: computed when the light curve is first loaded (the
    # data coverage of the chance probabilities), or after the mini-searches if no mode loaded it
    main_coincidences = None

    # ------------------------------------------------------------------------------------------------------------------
    # MINI-SEARCHES
    # ------------------------------------------------------------------------------------------------------------------
    info.update({'main_search_trigger': main_trigger, 'main_search_settings': main_search_settings, 'kois': koi_info,
                 'tces': tce_info, 'fp_objects': [k[1] for k in fp_object_keys], 'main_trigger_coincidences': None,
                 'modes': {}, 'secondary_search': [], 'warnings': []})
    panels = {}
    line_objects = None  # KOI and TCE transit times drawn on the folds (computed once, with the TCEs)
    secondary_objects = []  # masks of the secondary eclipses found in all_kois_tces (for all_kois_tces_secondaries)
    secondary_min_period = args.secondary_min_period if args.secondary_min_period is not None else 2 * float(np.max(tm.Durations))
    object_ephemerides = {('KOI', k['kepoi_name']): (k['koi_period'], k['koi_time0bk'], k['koi_duration']) for k in koi_info}
    object_ephemerides.update({('TCE', t['name']): (t['tce_period'], t['tce_time0bk'], t['tce_duration']) for t in tce_info})

    for mode in modes_to_run:
        res = {}
        # modes that are not needed for this target
        if mode == 'all_kois_tces_half' and len(fp_object_keys) == 0:
            info['modes'][mode] = {'skipped': 'no FP object (FALSE POSITIVE KOI or TCE without a CANDIDATE/CONFIRMED KOI)'}
            continue
        if mode == 'all_kois_tces_secondaries' and len(secondary_objects) == 0:
            info['modes'][mode] = {'skipped': 'no secondary eclipse with stat > {} x main-search best_stat was found'.format(args.secondary_stat_factor)}
            continue
        targ = target_class.KeplerTarget(target_id=target_id, data_location=args.data_location, output_location=None,
                                         load_pickled_attributes=False, allow_output_folder_creation=False,
                                         allow_data_folder_creation=False, problems_folder=out_folder,
                                         add_prefix_to_problems_folder=False, clean_problems_file=False)
        targ.klc = spip.KeplerLightCurve(target_id=targ.target_id, get_data=True, data_location=targ.data_location, output_location=None,
                                         m_1_3_r_s=targ.m_1_3_r_s, allow_data_folder_creation=False, allow_output_folder_creation=False)
        klc = targ.klc
        targ.n_quarters = len(klc.quarters)
        targ.bad_fft_check()  # informative here: the main search did not stop on this target
        res['n_quarters'], res['is_bad_fft'] = targ.n_quarters, bool(targ.is_bad_fft)
        t_min = np.nanmin([np.nanmin(t) for t in klc.times])
        t_max = np.nanmax([np.nanmax(t) for t in klc.times])
        if line_objects is None:
            line_objects = get_objects_to_mask(targ, koi_cum_rows, koi_dr25_rows, tce_rows, include_tces=True, t_min=t_min, t_max=t_max,
                                               duration_factor=args.mask_duration_factor, nsigma=args.ephemeris_nsigma)
            info['data_time_range'] = [float(t_min), float(t_max)]
            # NEW 2026-12-08: data coverage of the chance probabilities, from the light curve as loaded (no object masked
            # yet): the big-hole masks that KeplerLightCurve makes when it loads the data (holes of at most Max_small_hole
            # cadences are not holes, single isolated points are); NaN times count as holes
            raw_light_curve = {'times': [np.array(klc.times[q], dtype=float) for q in klc.quarters],
                               'big_hole_masks': [np.array(klc.big_hole_masks[q], dtype=bool) for q in klc.quarters]}
            main_coincidences = get_coincidences(period_0, ftt_0, temp_0, main_trigger['best_int_score'], koi_match_table, tce_match_table)

        # masking
        if mode == 'search_masks':
            objects = []
            if targ.is_koi:
                targ.mask_koi_planet(modify_self_klc=True, return_durations_transit_times=False,
                                     mask_candidates=pp.Mask_kepler_candidates, mask_false_positives=pp.Mask_kepler_false_positives,
                                     mask_bright_candidates=pp.Mask_kepler_bright_candidates,
                                     bright_candidate_mes=pp.Kepler_bright_candidate_mes, bright_candidate_ses=pp.Kepler_bright_candidate_ses)
            main_wf_tds = None
            res['shortest_masked_period'] = None
        else:
            wide = mode == 'all_kois_tces_wide'
            objects = get_objects_to_mask(targ, koi_cum_rows, koi_dr25_rows, tce_rows, include_tces=(mode != 'all_kois'), t_min=t_min,
                                          t_max=t_max, duration_factor=args.mask_duration_factor,
                                          nsigma=args.wide_nsigma if wide else args.ephemeris_nsigma,
                                          min_widen_fraction=args.wide_min_duration_fraction if wide else 0.,
                                          half_period_keys=fp_object_keys if mode == 'all_kois_tces_half' else ())
            if mode == 'all_kois_tces_secondaries':
                objects += secondary_objects
            for obj in objects:
                if obj['masked']:
                    klc.mask_ephemeris(durations=obj['durations_days'] + 2 * args.mask_safety_cadences * klc.dt_days,
                                       transit_times=obj['transit_times'])
            masked_periods = [s['period'] for obj in objects for s in obj['sources'] if s['masked'] and np.isfinite(s['period'])]
            res['shortest_masked_period'] = min(masked_periods) if len(masked_periods) > 0 else None
            main_wf_tds = None
            if res['shortest_masked_period'] is not None and res['shortest_masked_period'] < args.p_short_main_wf:
                main_wf_tds, main_mean_total, main_support = get_main_search_whitening(main_conditioned_data_file)
        res['used_main_search_whitening'] = main_wf_tds is not None
        res['masked_objects'] = [{k: v for k, v in obj.items() if k not in ('transit_times', 'durations_days')} for obj in objects]
        for obj, obj_res in zip(objects, res['masked_objects']):
            obj_res['n_mask_windows_in_data'] = 0 if obj['transit_times'] is None else int(np.sum((obj['transit_times'] >= t_min) & (obj['transit_times'] <= t_max)))
        # NEW 2026-12-08 (run fix): the fraction of the data left after the masking, per quarter. If a quarter has no data
        # left (e.g. all_kois_tces_half for a 0.54 d FP object: masks at phases 0 and 0.5 cover the whole period), the
        # pipeline conditioning cannot run: the mode is skipped, with the reason, and the other modes go on
        n_data = [int(np.sum(~np.isnan(klc.fluxes[q]))) for q in klc.quarters]
        n_left = [int(np.sum(np.asarray(klc.masks[q], dtype=bool) & ~np.isnan(klc.fluxes[q]))) for q in klc.quarters]
        res['data_fraction_left_per_quarter'] = [float(l / d) if d > 0 else None for l, d in zip(n_left, n_data)]
        empty_quarters = [q for q in klc.quarters if n_left[q] == 0 and n_data[q] > 0]
        if empty_quarters:
            res['skipped'] = 'masking leaves no data in {} of {} quarters (data left in all quarters: {:.1%}); not searched'.format(
                len(empty_quarters), len(n_data), sum(n_left) / max(sum(n_data), 1))
            info['modes'][mode] = res
            del targ, klc
            gc.collect()
            continue

        # conditioning and single-event search, as in run_ses_search
        if main_wf_tds is None:
            condition_data_as_search(klc)
        else:
            condition_data_as_search(klc, main_wf_tds=main_wf_tds, main_mean_total=main_mean_total)
            del main_wf_tds
        targ.was_notched = klc.was_notched
        klc.condition_templates()
        targ.check_detectable_radius(stellar_radius=targ.stellar_radius)  # informative, as in run_ses_search
        res['snr_max_detectable_radius'] = targ.snr_max_detectable_radius
        klc.detect_single_transits(apply_veto=True, gaussianize=True, save_no_veto_no_score_cor_stats_as_attr=False)
        # -> the main search kept a copy of the unvetted statistics as an attribute (=True); it does not change the search
        klc.connect_quarters()
        klc.interleave_shifts(delete_fulls=False)  # run_main_search -> run_ses_search(delete_full_stats=False)

        # periodicity search of one chunk, as in run_periodicity_search
        whitened_templates_td = klc.whitened_templates_td  # delete_irrelevant removes it from klc; needed for the plots
        p_max = min(klc.t_mission / 2, pp.P_max_search)
        targ.set_periodicity_search_parameters(p_min=pp.P_min_search, p_max=p_max, per_phases_per_chunk=pp.Per_phases_per_chunk,
                                               duty_cycle=spip.Duty_cycle, force_overwrite=True)
        klc.delete_irrelevant()
        targ.periods_in_chunks = klc.make_periods_chunks(p_min=targ.p_min, p_max=targ.p_max, per_phases_per_chunk=targ.per_phases_per_chunk,
                                                         duty_cycle=targ.duty_cycle, dt=klc.dt_days, t_mission=klc.t_mission)
        targ.calculate_baseline_integral_score_rate(baseline_rate_period=pp.Baseline_rate_period)
        # the chunk whose period grid contains the main-search period (NOT best_best_candidates_concat_index, see the docstring)
        chunk_index, res['chunk'] = select_chunk(targ.periods_in_chunks, period_0)
        chunk = targ.periods_in_chunks[chunk_index]
        res['chunk_index'], res['chunk_period_range'] = chunk_index, res['chunk']['chunk_period_range']
        res['search_settings'] = {'p_min': targ.p_min, 'p_max': targ.p_max, 'per_phases_per_chunk': targ.per_phases_per_chunk,
                                  'duty_cycle': targ.duty_cycle, 'log_baseline_int_score_rate': targ.log_baseline_int_score_rate,
                                  'baseline_rate_period': targ.baseline_rate_period}
        # the search settings must be those of the main search, otherwise the scores are not comparable
        res['search_settings_match_main_search'] = bool(all(np.isclose(res['search_settings'][key], main_search_settings[key], rtol=1e-6)
                                                            for key in main_search_settings))
        # delete_mes=False: the periodic statistics of the chunk are kept for stats_at_ephemeris, deleted right after
        best_candidates_concat, failures = targ.search_periodicity_over_chunks(
            period_chunks=[chunk], force_interleave_shifts=False,
            min_required_nonzero_transits_number=spip.Min_required_nonzero_transits_number,
            min_required_nonzero_transits_fraction=spip.Min_required_nonzero_transits_fraction,
            overlap_period_bins=spip.P_bins_overlap, report_exceptions=True, problem_description=mode + ': ',
            return_failures=True, save_search_time=True, save_veto_masks=True, delete_full_stats=True, delete_mes=False,
            print_no_trigger_found=True)
        res['failures'] = failures
        res['chunk_searched'] = len(best_candidates_concat) > 0
        np.save(out_path(f'{target_id}_best_periodic_scores_{mode}.npy'), np.array(best_candidates_concat, dtype=object), allow_pickle=True)
        targ.find_best_trigger_from_per_chunks(best_candidates_concat=best_candidates_concat)
        res['best_trigger'] = {'best_int_score': targ.best_int_score, 'best_stat': targ.best_stat, 'best_per': targ.best_per,
                               'best_ftt': targ.best_ftt, 'best_temp': targ.best_temp, 'best_gauss_stat': targ.best_gauss_stat}
        res['is_threshold_crossing'] = bool(np.isfinite(targ.best_int_score) and targ.best_int_score >= pp.Score_candidate_search)

        # statistic of this mini-search at the main-search ephemeris (nearest grid point)
        if res['chunk_searched'] and getattr(klc, 'periods', None) is not None:
            try:
                res['at_main_ephemeris'] = stats_at_ephemeris(klc, period_0, ftt_0, targ.log_baseline_int_score_rate, temp_0)
            except Exception:
                res['at_main_ephemeris'] = {'searched': True, 'error': traceback.format_exc(limit=3)}
        else:
            res['at_main_ephemeris'] = {'searched': False}
        klc.delete_mes()

        # secondary eclipses of the FP objects: with everything masked (all_kois_tces), search the period of every FP object
        # (all phases and templates); a TCE that is the ephemeris of an FP KOI is not searched again
        if mode == 'all_kois_tces' and 'all_kois_tces_secondaries' in modes_to_run:
            searched_periods = []
            tce_ephemeris_koi = {t['name']: t['ephemeris_koi'] for t in tce_info}
            for kind, name in fp_object_keys:
                p_obj, epoch_obj, dur_obj_h = object_ephemerides[(kind, name)]
                entry = {'object': name, 'kind': kind, 'period': p_obj, 'epoch': epoch_obj, 'duration_hours': dur_obj_h, 'masked': False}
                if kind == 'TCE' and ('KOI', tce_ephemeris_koi.get(name)) in fp_object_keys:
                    entry['skipped'] = 'ephemeris of {} (searched as the KOI)'.format(tce_ephemeris_koi[name])
                elif not (np.isfinite(p_obj) and p_obj > 0):
                    entry['skipped'] = 'no usable period'
                elif p_obj < secondary_min_period:
                    entry['skipped'] = 'period shorter than {:.2f} d (2 x the longest template)'.format(secondary_min_period)
                elif any(abs(p_obj / p - 1) < 1e-4 for p in searched_periods):
                    entry['skipped'] = 'same period as an object already searched'
                else:
                    searched_periods.append(p_obj)
                    try:
                        entry.update(search_object_period(targ, p_obj, '{}: secondary search at the period of {}: '.format(mode, name)))
                    except Exception:
                        entry['error'] = traceback.format_exc(limit=3)
                if entry.get('best_template') is not None and np.isfinite(entry['best_stat']):
                    entry['phase_from_primary'] = float(((entry['best_ftt'] - epoch_obj) / entry['best_period']) % 1) if np.isfinite(epoch_obj) else None
                    entry['stat_over_main_best_stat'] = entry['best_stat'] / main_trigger['best_stat']
                    entry['masked'] = bool(entry['best_stat'] > args.secondary_stat_factor * main_trigger['best_stat'])
                    if entry['masked']:
                        n = np.arange(np.ceil((t_min - entry['best_ftt']) / entry['best_period']) - 1,
                                      np.floor((t_max - entry['best_ftt']) / entry['best_period']) + 2)
                        dur_s = tm.Durations[entry['best_template']]
                        secondary_objects.append(dict(
                            name='secondary of ' + name, kind='SEC', parent=(kind, name), disposition='', masked=True, reason='', half_period_masked=False,
                            sources=[dict(source='secondary search', period=entry['best_period'], epoch=entry['best_ftt'], duration_hours=dur_s * 24,
                                          ttv=False, masked=True, reason='', n_transits_masked=int(len(n)), n_half_period_windows=0,
                                          max_timing_sigma_hours=0., max_widening_per_side_hours=0.)],
                            transit_times=entry['best_ftt'] + n * entry['best_period'],
                            durations_days=np.ones(len(n)) * dur_s * args.mask_duration_factor))
                info['secondary_search'].append(entry)

        # folds: main-search ephemeris with the MAIN-SEARCH template (always), and the best trigger of this mini-search with
        # its best template
        panels[(mode, 'main')] = get_fold_panel(klc, whitened_templates_td, period_0, ftt_0, temp_0, zoom_wing)
        res['main_ephemeris_fold_template'] = panels[(mode, 'main')]['template']
        res['main_ephemeris_snr_single_template'] = panels[(mode, 'main')]['snr_single_template']
        res['main_ephemeris_n_transits_nonzero'] = panels[(mode, 'main')]['n_transits_nonzero']
        if np.isfinite(targ.best_per) and np.isfinite(targ.best_ftt) and isinstance(targ.best_temp, (int, np.integer)):
            panels[(mode, 'own')] = get_fold_panel(klc, whitened_templates_td, targ.best_per, targ.best_ftt, targ.best_temp, zoom_wing)
            res['own_snr_single_template'] = panels[(mode, 'own')]['snr_single_template']
            res['best_trigger_coincidences'] = get_coincidences(targ.best_per, targ.best_ftt, targ.best_temp, targ.best_int_score,
                                                                koi_match_table, tce_match_table)
        info['modes'][mode] = res

        del targ, klc, whitened_templates_td, best_candidates_concat
        gc.collect()

    if main_coincidences is None:  # no mode loaded the light curve: coverage from the observed quarters
        main_coincidences = get_coincidences(period_0, ftt_0, temp_0, main_trigger['best_int_score'], koi_match_table, tce_match_table)
    info['main_trigger_coincidences'] = main_coincidences
    info['coverage'] = {'{}, duration {:.4f} d'.format(*key): {'level': c['level'], 'good_days': c['good_days'], 't_start': c['t_start'],
                                                               't_end': c['t_end'], 'n_intervals': int(len(c['starts']))}
                        for key, c in coverage_cache.items()}

    # ------------------------------------------------------------------------------------------------------------------
    # MAIN SEARCH WHITENED FLUX (conditioned data and connected stats of the main search, read only)
    # ------------------------------------------------------------------------------------------------------------------
    targ = target_class.KeplerTarget(target_id=target_id, data_location=args.data_location, output_location=None,
                                     load_pickled_attributes=False, allow_output_folder_creation=False, allow_data_folder_creation=False,
                                     problems_folder=out_folder, add_prefix_to_problems_folder=False, clean_problems_file=False)
    klc = spip.KeplerLightCurve(target_id=targ.target_id, get_data=True, data_location=targ.data_location, output_location=None,
                                m_1_3_r_s=targ.m_1_3_r_s, allow_data_folder_creation=False, allow_output_folder_creation=False)
    klc.load_conditioned_data(file=main_conditioned_data_file)
    klc.load_connected_stats(file_path=main_connected_stats_file)
    klc.interleave_shifts(delete_fulls=True)
    panels[('main_search', 'main')] = get_fold_panel(klc, klc.whitened_templates_td, period_0, ftt_0, temp_0, zoom_wing)
    info['main_search_trigger']['main_ephemeris_snr_single_template'] = panels[('main_search', 'main')]['snr_single_template']
    del targ, klc
    gc.collect()

    # ------------------------------------------------------------------------------------------------------------------
    # WARNINGS (json "warnings" and the bottom of the figure)
    # ------------------------------------------------------------------------------------------------------------------
    def add_warning(code, obj, text):
        info['warnings'].append({'code': code, 'object': obj, 'text': text})

    def fmt_num(value):
        return '{:.2f}'.format(value) if value is not None and np.isfinite(value) else 'n/a'

    def fmt_p(value):
        return '{:.2g}'.format(value) if value is not None and np.isfinite(value) else 'n/a'

    def stat_at_main(m):
        here = info['modes'].get(m, {}).get('at_main_ephemeris', {})
        return here.get('stat', np.nan) if here.get('searched') and 'error' not in here else np.nan

    threshold = pp.Score_candidate_search
    t_lo, t_hi = info['data_time_range']
    dur_trig = tm.Durations[temp_0]
    # 1. period relations (find_koi_name / find_tce_match of the main-search trigger, CHANGED 2026-12-07: taken from their
    # entries; CHANGED 2026-12-08: chance probability of chance_coincidence_probabilities) of the trigger and every KOI,
    # every TCE that is not the ephemeris of a KOI; then every secondary found (period_relation directly)
    koi_res, tce_res = main_coincidences['koi'], main_coincidences['tce']
    main_chance = {} if main_coincidences['chance'] is None else main_coincidences['chance']['objects']

    def chance_text(name):
        # observed coincidences (trigger transits with data) and their chance probability, for one chance object
        c = main_chance.get(name)
        if c is None or c.get('p_chance_ge') is None:
            return 'chance probability: n/a'
        if c['n_coincident'] == 0:
            return 'no trigger transit with data coincides (expected by chance {:.2f} of {})'.format(c['expected_coincidences'], c['n_with_data'])
        return '{}/{} trigger transits with data coincide (chance p(>={})={}, expected by chance {:.2f})'.format(
            c['n_coincident'], c['n_with_data'], c['n_coincident'], fmt_p(c['p_chance']), c['expected_coincidences'])

    koi_entry_of = {} if koi_res is None else dict(koi_res['all_objects'])
    tce_entry_of = {} if tce_res is None else {'TCE {}'.format(e['tce_plnt_num']): e for e in tce_res['all_objects'].values()}
    relation_objects = [(k['kepoi_name'], k['disposition_used'], k['is_fp_object'], koi_entry_of.get(k['kepoi_name'])) for k in koi_info]
    relation_objects += [(t['name'], 'TCE' + (' (DR25 link: {})'.format(t['dr25_linked_koi']) if t['dr25_linked_koi'] else ' (no KOI)'),
                          t['is_fp_object'], tce_entry_of.get(t['name'])) for t in tce_info if t['ephemeris_koi'] is None]
    for name, disposition, is_fp, e in relation_objects:
        if e is None or e['period_relation'] is None:
            continue
        h = e['period_relation']
        if h['same_phase']:
            code = ('SAME_EPHEMERIS' if h['k'] == 1 else 'HARMONIC_SAME_PHASE' if h['relation'] == 'P_trig = k P'
                    else 'OBJECT_TRANSITS_ALL_ON_TRIGGER_TRANSITS')
        else:
            code = 'SAME_PERIOD_OTHER_PHASE' if h['k'] == 1 else 'HARMONIC_OTHER_PHASE'
        p_short = e['koi_period'] if h['relation'] == 'P_trig = k P' else period_0
        near_half = abs(abs(h['offset_days']) - p_short / 2) <= h['tolerance_hours'] / 24
        add_warning(('FP_' if is_fp else '') + code, name, '{} {} [{}]: {} with k={} (offsets spread {:.2f} h over the data, tol {:.2f} h); offset {:+.3f} d = phase {:+.3f}{}{}; '
                    '{}'.format(
            'FP object' if is_fp else 'object', name, disposition, h['relation'], h['k'], h['offset_spread_hours'], h['tolerance_hours'], h['offset_days'],
            h['phase'], ' (phase 0.5: secondary eclipse of a circular binary?)' if near_half and not h['same_phase'] else '',
            '; every transit of the object is on a trigger transit, the trigger has {} transits per object transit'.format(h['k'])
            if code.endswith('ALL_ON_TRIGGER_TRANSITS') else '', chance_text(name)))
        info['warnings'][-1]['period_relation'] = h
    for s in info['secondary_search']:
        if s.get('best_template') is None or not np.isfinite(s.get('best_stat', np.nan)):
            continue
        h = period_relation(period_0, ftt_0, s['best_period'], s['best_ftt'], 0.5 * max(dur_trig, tm.Durations[s['best_template']]),
                            t_lo, t_hi, args.harmonic_kmax)
        text = 'secondary search at the period of {} (P={:.5f} d): best stat {:.2f} = {:.2f} x main-search best_stat, phase {:.3f} from the primary, {}{}'.format(
            s['object'], s['best_period'], s['best_stat'], s['stat_over_main_best_stat'], s['phase_from_primary'] if s['phase_from_primary'] is not None else np.nan,
            'MASKED in all_kois_tces_secondaries' if s['masked'] else 'not masked (weaker than the trigger)',
            '' if h is None else '; trigger: {} k={}, {}'.format(h['relation'], h['k'], 'same phase' if h['same_phase'] else 'phase {:+.3f}'.format(h['phase'])))
        add_warning('SECONDARY_FOUND' if s['masked'] else 'SECONDARY_WEAKER', s['object'], text)
    # 2. KOIs whose catalog ephemeris or duration disagrees with their own DR25 TCE (the KOI mask can miss part of the event)
    tce_by_num = {int(t['tce_plnt_num']): t for t in tce_info if np.isfinite(t['tce_plnt_num'])}
    for k in koi_info:
        if k['koi_tce_delivname'] != 'q1_q17_dr25_tce' or not np.isfinite(k['koi_tce_plnt_num']) or int(k['koi_tce_plnt_num']) not in tce_by_num:
            continue
        t = tce_by_num[int(k['koi_tce_plnt_num'])]
        if not all(np.isfinite(v) and v > 0 for v in (k['koi_period'], t['tce_period'], k['koi_duration'], t['tce_duration'])):
            continue
        if abs(k['koi_period'] / t['tce_period'] - 1) > 1e-3:
            continue  # the DR25 link is to another period (e.g. an EB secondary), see tce_info
        offset_h = ((k['koi_time0bk'] - t['tce_time0bk'] + k['koi_period'] / 2) % k['koi_period'] - k['koi_period'] / 2) * 24
        problems = []
        if abs(offset_h) > 0.5 * k['koi_duration']:
            problems.append('epoch offset {:+.2f} h > half the KOI duration'.format(offset_h))
        if k['koi_duration'] < 0.5 * t['tce_duration']:
            problems.append('KOI duration {:.2f} h < half the TCE duration {:.2f} h'.format(k['koi_duration'], t['tce_duration']))
        if problems:
            add_warning('KOI_TCE_EPHEMERIS_DISAGREE', k['kepoi_name'], '{} vs its DR25 {}: {}; the KOI-only mask can miss part of the event '
                        '(all_kois_tces masks both)'.format(k['kepoi_name'], t['name'], '; '.join(problems)))
    # 3. which masking kills the trigger (template-marginalized statistic at the main-search ephemeris vs Score_candidate_search)
    s_sm, s_k, s_kt = stat_at_main('search_masks'), stat_at_main('all_kois'), stat_at_main('all_kois_tces')
    survived_all_kois_tces = bool(np.isfinite(s_kt) and s_kt >= threshold)
    if 'search_masks' in modes_to_run and not (np.isfinite(s_sm) and s_sm >= threshold):
        add_warning('NOT_REPRODUCED', None, 'search_masks (main-search masking) gives stat {} < {} at the main-search ephemeris'.format(fmt_num(s_sm), threshold))
    if survived_all_kois_tces and main_coincidences['n_union'] > 0:
        add_warning('SURVIVES_ALL_KOIS_TCES_WITH_COINCIDENCES', None, 'stat {:.2f} >= {} with all KOIs and TCEs masked although {}/{} trigger transits '
                    'coincide with a KOI or TCE ({}/{} trigger transits with data coincide with at least one of them; chance p(>=)={})'.format(
                        s_kt, threshold, main_coincidences['n_union'], main_coincidences['total'], main_coincidences['n_total_coincident'],
                        main_coincidences['n_with_data'], fmt_p(main_coincidences['p_chance_total'])))
    for m, code in [('all_kois_tces_wide', 'KILLED_ONLY_BY_WIDE_MASK'), ('all_kois_tces_half', 'KILLED_ONLY_BY_HALF_PERIOD_MASK'),
                    ('all_kois_tces_secondaries', 'KILLED_ONLY_BY_SECONDARY_MASK')]:
        s_m = stat_at_main(m)
        if survived_all_kois_tces and np.isfinite(s_m) and s_m < threshold:
            add_warning(code, None, 'stat {:.2f} with all KOIs and TCEs masked, {:.2f} in {}'.format(s_kt, s_m, m))

    # ------------------------------------------------------------------------------------------------------------------
    # FIGURE: main search, then each mini-search folded on the main-search ephemeris, then each mini-search folded on
    # its own best trigger; one panel on top of the other, sharing the x axis
    # ------------------------------------------------------------------------------------------------------------------
    legend_line_chars = 28  # legend lines are broken at about this many characters (narrow legend, more lines)
    legend_fontsize = 8
    panel_height_in = 2.6
    text_fontsize, text_line_in = 6, 0.115  # bottom text: font size (pt) and line height (inches)

    def column_text(headers, statements, width=legend_line_chars):
        # header lines first (each wrapped at `width`), then the statements joined with ', ' into lines of at most `width`
        # characters (a single statement longer than `width` stays on its own line)
        lines = [line for h in headers for line in textwrap.wrap(h, width=width)]
        n_header_lines = len(lines)
        for s in statements:
            if len(lines) > n_header_lines and len(lines[-1]) + 2 + len(s) <= width:
                lines[-1] += ', ' + s
            else:
                lines.append(s)
        return '\n'.join(lines)

    def fold_statements(panel):
        # the ephemeris and template of the fold actually shown
        return ['P={:.4f} d'.format(panel['period']), 'ftt={:.3f}'.format(panel['ftt']),
                'template {} ({:.2f} h)'.format(panel['template'], tm.Durations[panel['template']] * 24),
                'single-template SNR={:.2f}'.format(panel['snr_single_template'])]

    def scores_statements(trig):
        return ['int. score={:.2f}'.format(trig['best_int_score']), 'stat={:.2f}'.format(trig['best_stat'])]

    def chunk_statement(res_mode):
        return 'searched chunk P={:.2f}-{:.2f} d'.format(*res_mode['chunk_period_range'])

    def match_statement(coinc):
        matches = [m for m in (coinc['koi_match'], coinc['tce_match']) if m is not None]
        return 'coincides with: ' + ', '.join(matches) if matches else 'no KOI/TCE coincidence'

    def has_trigger(trig):
        return trig is not None and trig['best_per'] is not None and np.isfinite(trig['best_per'])

    mode_titles = {'search_masks': 'search masking (repeated)', 'all_kois': 'all KOIs masked', 'all_kois_tces': 'all KOIs and TCEs masked',
                   'all_kois_tces_wide': 'all KOIs and TCEs masked, widened by max({:g} sigma, {:g}% of duration) per side'.format(
                       args.wide_nsigma, 100 * args.wide_min_duration_fraction),
                   'all_kois_tces_half': 'all KOIs and TCEs masked + FP objects also at phase 0.5',
                   'all_kois_tces_secondaries': 'all KOIs, TCEs and secondary eclipses of FP objects masked'}
    modes_ran = [m for m in modes_to_run if 'skipped' not in info['modes'][m]]
    first_mode = info['modes'][modes_ran[0]]
    # main search: its own trigger and its own scores
    rows = [(('main_search', 'main'), column_text(['Main search, whitened flux', 'folded on its trigger'],
                                                  fold_statements(panels[('main_search', 'main')]) + scores_statements(main_trigger)
                                                  + [chunk_statement(first_mode).replace('searched chunk', 'chunk'), match_statement(main_coincidences)]))]

    def main_ephemeris_row(m):
        # mini-search folded on the main-search ephemeris with the main-search template: the statistics of the mini-search there
        r = info['modes'][m]
        here = r['at_main_ephemeris']
        statements = fold_statements(panels[(m, 'main')]) + ['(main-search template)', chunk_statement(r)]
        if not here.get('searched'):
            statements += ['chunk not searched (too few possible transits)']
        elif 'error' in here:
            statements += ['statistic here: error, see json']
        else:
            statements += ['this search at this ephemeris:']
            statements += ['vetoed (MES veto)'] if here['vetoed'] else []
            if np.isfinite(here['stat']) and here['stat'] != 0:
                statements += ['stat={:.2f} (template-marginalized)'.format(here['stat'])]
            else:
                statements += ['no statistic (stat={}): transits masked or vetoed'.format(here['stat'])]
            statements += ['main-template SNR^2={}'.format(fmt_num(here['stat_main_template_snr2']))]
            statements += ['int. score={:.2f}'.format(here['int_score'])] if np.isfinite(here['int_score']) else []
            statements += ['best template here: {}'.format(here['best_template_here'])] if here['best_template_here'] is not None else []
            if not here['in_nominal_chunk_grid']:
                statements += ['(in the safety-overlap bins)']
        return ((m, 'main'), column_text(['Mini-search, ' + mode_titles[m], 'folded on the main-search ephemeris'], statements))

    def own_row(m):
        # mini-search folded on its own best trigger, with its best template
        r = info['modes'][m]
        best = r['best_trigger']
        statements = [chunk_statement(r)]
        if has_trigger(best) and (m, 'own') in panels:
            statements = fold_statements(panels[(m, 'own')]) + scores_statements(best) + [chunk_statement(r), match_statement(r['best_trigger_coincidences'])]
        return ((m, 'own'), column_text(['Mini-search, ' + mode_titles[m], 'folded on its best trigger' if has_trigger(best) else 'no trigger found'], statements))

    # order (user, 2026-12-07): search_masks (main ephemeris, own best); all_kois and all_kois_tces at the main ephemeris; their
    # own best triggers; then the additional modes, each at the main ephemeris and at its own best trigger. all_kois_tces_half is
    # shown only if the trigger survived all_kois_tces.
    if 'search_masks' in modes_ran:
        rows += [main_ephemeris_row('search_masks'), own_row('search_masks')]
    basic = [m for m in ('all_kois', 'all_kois_tces') if m in modes_ran]
    rows += [main_ephemeris_row(m) for m in basic] + [own_row(m) for m in basic]
    for m in ('all_kois_tces_wide', 'all_kois_tces_half', 'all_kois_tces_secondaries'):
        if m in modes_ran and (m != 'all_kois_tces_half' or survived_all_kois_tces):
            rows += [main_ephemeris_row(m), own_row(m)]
    info['panels_shown'] = [list(key) for key, _ in rows]

    # colors of the drawn objects: every KOI, and only the TCEs whose ephemeris does not match a KOI 1:1 (a TCE that matches a KOI
    # is the same object, so it gets no line and no color). Every drawn object has its own color, never repeated within a figure.
    # The fixed palette is ordered greedily so that each next color is as far as possible (CIELAB distance) from all the previous
    # ones and from red (template), grey (data points), black (bins) and white (background): the first 12 colors differ pairwise
    # by Delta E >= 37 (the largest star in run 15 has 11 drawn objects). If a star ever has more than 20 objects, the palette is
    # extended with evenly spaced hues, still without repetition.
    palette = ['#1f77b4', '#ff00ff', '#dcd300', '#000080', '#008856', '#e377c2', '#f38400', '#654522', '#f99379', '#17becf',
               '#808000', '#ff1493', '#6a5acd', '#2ca02c', '#875692', '#9acd32', '#00bfff', '#008080', '#b8860b', '#e68fac']
    tces_with_koi = {t['name'] for t in tce_info if t['ephemeris_koi'] is not None}
    drawn_keys = [('KOI', obj['name']) for obj in line_objects if obj['kind'] == 'KOI']
    drawn_keys += [('TCE', obj['name']) for obj in line_objects if obj['kind'] == 'TCE' and obj['name'] not in tces_with_koi]
    if len(drawn_keys) > len(palette):
        n_extra = len(drawn_keys) - len(palette)
        palette += [plt.cm.hsv((i + 0.5) / n_extra * 0.85) for i in range(n_extra)]
    colors = {key: palette[i] for i, key in enumerate(drawn_keys)}
    for obj in secondary_objects:  # a secondary eclipse gets the color of its FP object
        colors[('SEC', obj['name'])] = colors.get(tuple(obj['parent']), 'k')
    line_styles = {'KOI': '-', 'TCE': '--', 'SEC': ':'}

    def draw_catalog_lines(ax, period, ftt):
        # every masked transit time of every KOI (solid), of every TCE without a KOI match (dashed) and of every masked secondary
        # eclipse (dotted, color of its FP object), folded on (period, ftt), within the zoom window
        for obj in line_objects + secondary_objects:
            if obj['transit_times'] is None or (obj['kind'], obj['name']) not in colors:
                continue
            phases = (obj['transit_times'] - ftt + period / 2) % period - period / 2
            phases = np.unique(np.round(phases[np.abs(phases) <= zoom_wing], 2))
            for x in phases:
                ax.axvline(x, color=colors[(obj['kind'], obj['name'])], linestyle=line_styles[obj['kind']], linewidth=0.7 if obj['kind'] != 'SEC' else 1.0,
                           alpha=0.9, zorder=0)

    y_values = []
    for key, _ in rows:
        if key in panels:
            p = panels[key]
            good = np.isfinite(p['bins_flux'])
            y_values += list(p['bins_flux'][good] - p['bins_err'][good]) + list(p['bins_flux'][good] + p['bins_err'][good])
            y_values += list(p['template_flux'][np.isfinite(p['template_flux'])])
    y_lo, y_hi = (np.min(y_values), np.max(y_values)) if len(y_values) > 0 else (-1., 1.)
    y_pad = 0.1 * (y_hi - y_lo)

    fig, axs = plt.subplots(len(rows), 1, figsize=(11, panel_height_in * len(rows) + 1.5), sharex=True, sharey=True)
    for ax, (key, title) in zip(axs, rows):
        ax.plot([], [], ' ', label=title)
        if key in panels:
            p = panels[key]
            draw_catalog_lines(ax, p['period'], p['ftt'])
            ax.plot(p['fold_phase'], p['fold_flux'], 'o', color=(0.7, 0.7, 0.7), markersize=1, zorder=1)
            good = np.isfinite(p['bins_flux'])
            ax.errorbar(p['bins_phase'][good], p['bins_flux'][good], yerr=p['bins_err'][good], fmt='o', markersize=3, color='k',
                        ecolor='k', elinewidth=1.2, zorder=3, label='binned, bin {:.3f} d'.format(p['binwid']))
            ax.plot(p['template_time'], p['template_flux'], color='r', linewidth=1.5, zorder=2, label='whitened template, scaled')
        # legend outside, just right of the panel
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0, fontsize=legend_fontsize, frameon=True, handlelength=1.5)
        ax.grid(True, linewidth=0.4, alpha=0.6)
        ax.axhline(0, color='k', linewidth=0.5, zorder=0)
        ax.tick_params(axis='x', which='both', length=0, labelbottom=False)
    axs[-1].tick_params(axis='x', which='both', length=3.5, labelbottom=True)
    axs[-1].set_xlabel('Time from mid-transit, days')
    axs[0].set_xlim(-zoom_wing, zoom_wing)
    axs[0].set_ylim(y_lo - y_pad, y_hi + y_pad)
    fig.supylabel('Whitened flux')
    suptitle = fig.suptitle(f'KIC {target_id}: is the main-search trigger still there when all KOIs (and TCEs) are masked?', fontsize=10)

    # bottom text: one line per KOI and per TCE, each preceded by a circled dot of its color
    def fmt(value, spec):
        return format(value, spec) if value is not None and np.isfinite(value) else 'n/a'

    def ratio_text(p):
        return 'P_trig/P={}  P/P_trig={}'.format(fmt(period_0 / p, '.3f'), fmt(p / period_0, '.3f')) if np.isfinite(p) and p > 0 else 'P_trig/P=n/a'

    def coincidence_text(e, name=None):
        # CHANGED 2026-12-08: everything find_koi_name / find_tce_match return for this object (category, coincidences,
        # period relation), and the chance probability of chance_coincidence_probabilities (trigger transits with data)
        if e is None:
            return 'no coincidence result (see json errors)'
        if not e['valid_ephemeris']:
            return 'no usable ephemeris'
        text = '[{}] coincident trigger transits {}/{} predicted (gaps possible), coherent {}, tol=+-{} h, RMS={}'.format(
            e['category'].upper(), e['n_coincident'], e['n_trigger_transits'],
            '{} ({})'.format(e['coherent_support'], '1:1' if e['coherent_one_to_one'] else 'harmonic') if e['coherent_support'] > 0 else '0',
            fmt(e['tolerance_hours'], '.2f'), fmt(e['rms_hours'], '.2f') + ' h' if e['coherent_support'] > 0 else 'n/a')
        if name in main_chance:
            text += '; ' + chance_text(name)
        h = e['period_relation']
        if h is not None:
            text += '; period relation {} k={} {}'.format(h['relation'], h['k'], 'same phase' if h['same_phase'] else 'phase {:+.3f}'.format(h['phase']))
        if e['is_selected_match']:
            text += '  <== MATCH ({})'.format('direct' if e['is_direct'] else 'harmonic' if e['match_rule'] == 'ordinary' else 'MES fallback')
        return text

    def categories_text(coinc):
        # one line per trigger: THE matches and the best object of every category (find_koi_name / find_tce_match)
        parts = []
        for kind in ('koi', 'tce'):
            r = coinc[kind]
            if r is None:
                continue
            chance_objects_of = {} if coinc['chance'] is None else coinc['chance']['objects']

            def p_of(entry):
                c = chance_objects_of.get(object_label(kind, entry))
                return 'p={}'.format(fmt_p(c['p_chance'])) if c is not None and c.get('p_chance_ge') is not None else 'same object as a KOI'
            cats = ['{}: {} ({}/{}, {})'.format(c, object_label(kind, r[c]), r[c]['n_coincident'], r[c]['n_trigger_transits'], p_of(r[c]))
                    for c in ('exact_coincidence', 'harmonics', 'coincident_transits', 'same_or_harmonic_period_different_phase') if r[c] is not None]
            parts.append('{} match: {}; {}'.format(kind.upper(), coinc[kind + '_match'] or 'none', ', '.join(cats) if cats else 'no category'))
        parts.append('all KOIs/TCEs together: {}/{} trigger transits with data coincide with at least one, chance p={}'.format(
            coinc['n_total_coincident'], coinc['n_with_data'], fmt_p(coinc['p_chance_total'])))
        if coinc['chance_error']:
            parts.append('chance probability error, see json')
        if coinc['errors']:
            parts.append('errors: ' + '; '.join(coinc['errors']))
        return ' | '.join(parts)

    def koi_mask_sources(name):
        objs = [o for o in line_objects if o['kind'] == 'KOI' and o['name'] == name]
        return ', '.join(s['source'].replace(' linear', '') + ('' if s['masked'] else ' (unusable)') for s in objs[0]['sources']) if objs else 'not masked'

    def object_detail_lines(name):
        # NEW 2026-12-08: vetting in plain words and the coincidence story of the main-search trigger with this object
        lines = [(None, '    vetting: ' + vetting_of[name]['short'])] if name in vetting_of and vetting_of[name]['short'] else []
        story = main_coincidences['stories'].get(name)  # not drawn when nothing coincides and there is no period relation (it is in the json)
        return lines + ([(None, '    story: ' + story)] if story and not story.startswith('No trigger transit coincides') else [])

    text_lines = []  # (color or None, text)
    text_lines += [(None, 'KIC {}: {} quarters of long-cadence data. Main-search trigger P={:.5f} d, ftt={:.4f}, template {} ({:.2f} h): '
                          '{} transits predicted in the observed quarters (predicted: some can fall in data gaps).'.format(
                              target_id, first_mode['n_quarters'], period_0, ftt_0, temp_0, tm.Durations[temp_0] * 24, main_coincidences['total']))]
    main_chance_info = main_coincidences['chance'] or {}
    text_lines += [(None, 'Coincidence (find_koi_name rules, as in the KOI/TCE coincidence tables, linear catalog ephemerides): a predicted trigger '
                          'transit coincides with a KOI/TCE transit if the mid-times differ by at most tol = (KOI/TCE duration + trigger '
                          'duration) / 2; coherent = largest group with one cycle ratio; RMS = rms timing offset of that group. [CATEGORY]: '
                          'EXACT_COINCIDENCE (1:1), HARMONICS (other cycle ratio, or long-period MES fallback), SAME_OR_HARMONIC_PERIOD_DIFFERENT_PHASE, '
                          'COINCIDENT_TRANSITS (too few / not coherent), NONE.')]
    text_lines += [(None, 'Chance p (timing only): the probability that a trigger unrelated to the object, with the same duration and the same number of '
                          'transits ({}) in the data span, any period that gives that number of transits (within {:.2f}-{:.2f} d; log-uniform) and a random '
                          'epoch, has at least as many transits with data on transits of the object; only trigger transits with data count (distance-to-hole '
                          'rule of the pipeline, coverage: {}). A TCE with the ephemeris of a KOI is the same object and counts once. "All together": the '
                          'same for the transits of all the objects folded into one ephemeris. Details: Kepler_catalog_paper/notes/'
                          'chance_coincidence_probability.tex.'.format(
                              main_chance_info.get('n_trigger_transits', 'n/a'), *((main_chance_info.get('period_grid') or {}).get(key, np.nan) for key in ('p_min', 'p_max')),
                              main_chance_info.get('coverage_level', 'n/a')))]
    text_lines += [(None, 'Main-search trigger: ' + categories_text(main_coincidences))]
    koi_entries = koi_entry_of
    text_lines += [(None, 'KOIs (DR25 KOI table + cumulative-table-only KOIs):' if koi_info else 'KOIs: none')]
    for k in koi_info:
        e = koi_entries.get(k['kepoi_name'])
        text_lines += [(colors.get(('KOI', k['kepoi_name'])), '{} {} [{}]  P={} d  t0={}  dur={} h  depth={} ppm  MES={}  SES={}  |  {}  |  {}  |  masked with: {}'.format(
            k['kepoi_name'], k['koi_disposition'], k['provenance'], fmt(k['koi_period'], '.5f'), fmt(k['koi_time0bk'], '.4f'),
            fmt(k['koi_duration'], '.2f'), fmt(k['koi_depth'], '.0f'), fmt(k['koi_max_mult_ev'], '.2f'), fmt(k['koi_max_sngle_ev'], '.2f'),
            ratio_text(k['koi_period']), coincidence_text(e, k['kepoi_name']), koi_mask_sources(k['kepoi_name'])))]
        text_lines += object_detail_lines(k['kepoi_name'])
    tce_entries = tce_entry_of
    tces_alone = [t for t in tce_info if t['ephemeris_koi'] is None]
    text_lines += [(None, 'DR25 TCEs whose ephemeris does not match a KOI 1:1:' if tces_alone else
                          ('DR25 TCEs: all have the ephemeris of a KOI' if tce_info else 'DR25 TCEs: none'))]
    for t in tces_alone:
        e = tce_entries.get(t['name'])
        text_lines += [(colors.get(('TCE', t['name'])), '{}{}{}  P={} d  t0={}  dur={} h  depth={} ppm  MES={}  SES={}  |  {}  |  {}'.format(
            t['name'], ' (rogue)' if t.get('tce_rogue_flag') == 1 else '', ' (DR25 link: {})'.format(t['dr25_linked_koi']) if t['dr25_linked_koi'] else '',
            fmt(t['tce_period'], '.5f'), fmt(t['tce_time0bk'], '.4f'), fmt(t['tce_duration'], '.2f'), fmt(t.get('tce_depth'), '.0f'),
            fmt(t['tce_max_mult_ev'], '.2f'), fmt(t.get('tce_max_sngle_ev'), '.2f'), ratio_text(t['tce_period']),
            coincidence_text(e, t['name'])))]
        text_lines += object_detail_lines(t['name'])
    for t in tce_info:
        if t['ephemeris_koi'] is not None:
            e = tce_entries.get(t['name'])
            text_lines += [(None, '{}: ephemeris of {} (1:1), not repeated{}; MES={}  SES={}; {}; vetting: {}'.format(
                t['name'], t['ephemeris_koi'], '' if t['dr25_linked_koi'] in (None, t['ephemeris_koi']) else ' (DR25 link: {})'.format(t['dr25_linked_koi']),
                fmt(t['tce_max_mult_ev'], '.2f'), fmt(t.get('tce_max_sngle_ev'), '.2f'), coincidence_text(e), t['vetting']['short']))]
    text_lines += [(None, 'Trigger transits coinciding with at least one KOI or TCE: {}/{} predicted; {}/{} with data, chance p={} (all objects together).'.format(
        main_coincidences['n_union'], main_coincidences['total'], main_coincidences['n_total_coincident'], main_coincidences['n_with_data'],
        fmt_p(main_coincidences['p_chance_total'])))]
    for m in modes_to_run:
        if 'skipped' in info['modes'][m]:
            text_lines += [(None, '{}: not run ({})'.format(mode_titles[m], info['modes'][m]['skipped']))]
            continue
        if m == 'search_masks':
            text_lines += [(None, mode_titles[m] + ': mask_koi_planet with the pipeline_parameters defaults, as in the main search')]
            continue
        r = info['modes'][m]
        not_masked = [o['name'] for o in r['masked_objects'] if not o['masked']]
        widening = ''
        if m == 'all_kois_tces_wide':
            widening = '; every mask widened per side by max({:g} sigma, {:g} x duration)'.format(args.wide_nsigma, args.wide_min_duration_fraction)
        elif args.ephemeris_nsigma > 0:
            widening = '; cumulative-table ephemerides widened by {} sigma per side'.format(args.ephemeris_nsigma)
        half = [o['name'] for o in r['masked_objects'] if o.get('half_period_masked')]
        text_lines += [(None, '{}: {} objects masked, each with all its ephemerides (width {} x duration + {} cadences per side{}){}{}{}{}'.format(
                                  mode_titles[m], sum(o['masked'] for o in r['masked_objects']), args.mask_duration_factor, args.mask_safety_cadences,
                                  widening, ', main-search whitening filters used' if r['used_main_search_whitening'] else '',
                                  (', also at phase 0.5: ' + ', '.join(half)) if half else '',
                                  (', secondary eclipses: ' + ', '.join(o['name'] for o in r['masked_objects'] if o['kind'] == 'SEC'))
                                  if m == 'all_kois_tces_secondaries' else '',
                                  (', NOT masked (no ephemeris): ' + ', '.join(not_masked)) if not_masked else ''))]
    for m in modes_ran:  # NEW 2026-12-07: coincidences of the best trigger of every mini-search
        r = info['modes'][m]
        if 'best_trigger_coincidences' in r:
            text_lines += [(None, '{}, best trigger P={:.5f} d ftt={:.4f}: {}'.format(mode_titles[m], r['best_trigger']['best_per'], r['best_trigger']['best_ftt'],
                                                                                    categories_text(r['best_trigger_coincidences'])))]
    if 'all_kois_tces_half' in modes_ran and not survived_all_kois_tces:
        text_lines += [(None, 'all_kois_tces_half ran but is not shown: the trigger did not survive all_kois_tces (stat at the main-search ephemeris < {}); '
                              'its values are in the json.'.format(threshold))]
    text_lines += [(None, 'Vertical lines: masked transit times of the KOIs (solid), TCEs (dashed) and masked secondary eclipses (dotted), folded on the '
                          'ephemeris of each panel.')]
    text_lines += [(None, 'WARNINGS:' if info['warnings'] else 'WARNINGS: none')]
    text_lines += [(None, '  [{}] {}'.format(w['code'], w['text'])) for w in info['warnings']]
    wrapped = []  # (color or None, text): continuation lines have no dot
    for color, text in text_lines:
        for n, line in enumerate(textwrap.wrap(text, width=200, subsequent_indent='    ')):
            wrapped.append((color if n == 0 else None, line))
    n_text_lines = len(wrapped)
    fig.set_figheight(fig.get_figheight() + text_line_in * n_text_lines)
    fig.subplots_adjust(hspace=0.04, top=1 - 0.5 / fig.get_figheight(), bottom=(text_line_in * n_text_lines + 0.7) / fig.get_figheight())
    suptitle.set_y(1 - 0.15 / fig.get_figheight())  # 0.15 inch below the top edge, above the first panel
    suptitle.set_va('top')
    # a legend is never taller than its panel (smaller font if needed); the figure is widened to hold the legends on the right
    renderer = fig.canvas.get_renderer()
    for ax in axs:
        leg = ax.get_legend()
        while leg.get_window_extent(renderer).height > ax.get_window_extent(renderer).height and leg.get_texts()[0].get_fontsize() > 4:
            for t in leg.get_texts():
                t.set_fontsize(t.get_fontsize() - 0.5)
    legend_width_in = max(ax.get_legend().get_window_extent(renderer).width for ax in axs) / fig.dpi
    left_in, axes_width_in = 0.8, 9.
    text_width_in = 200 * 0.6 * text_fontsize / 72 + 0.4  # monospace characters are 0.6 em wide
    fig.set_figwidth(max(left_in + axes_width_in + 0.01 * axes_width_in + legend_width_in + 0.15, text_width_in))
    fig.subplots_adjust(left=left_in / fig.get_figwidth(), right=(left_in + axes_width_in) / fig.get_figwidth())
    for n, (color, line) in enumerate(wrapped):
        y = (0.05 + (n_text_lines - 1 - n) * text_line_in) / fig.get_figheight()
        if color is not None:
            fig.text(0.08 / fig.get_figwidth(), y, r'$\odot$', color=color, fontsize=text_fontsize + 2, va='bottom', ha='left')
        fig.text(0.25 / fig.get_figwidth(), y, line, fontsize=text_fontsize, va='bottom', ha='left', family='monospace')
    fig.savefig(out_path(f'{target_id}_folded_whitened_koi_masking.png'), dpi=300)
    plt.close(fig)

    info['status'] = 'done'
    info['finished'] = str(datetime.datetime.now())
    with open(out_path(f'{target_id}_anti_coincidence_info.json'), 'w') as f:
        json.dump(json_safe(info), f, indent=1)

except Exception:
    # keep what is known and the traceback, then fail as usual
    info['status'] = 'error'
    info['error'] = traceback.format_exc()
    with open(out_path(f'{target_id}_anti_coincidence_info.json'), 'w') as f:
        json.dump(json_safe(info), f, indent=1)
    raise

finally:
    shutil.rmtree(mpl_config_folder, ignore_errors=True)
