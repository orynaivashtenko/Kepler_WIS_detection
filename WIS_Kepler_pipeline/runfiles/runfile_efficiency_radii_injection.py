#!/usr/bin/env python3


import os

core_num = "1"
os.environ["OMP_NUM_THREADS"] = core_num  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = core_num  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = core_num  # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = core_num  # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = core_num  # export NUMEXPR_NUM_THREADS=6

import numpy as np
import json
import time
import copy
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
import target_class
from locations import Efficiency_output_folder, Data_location
from runfiles_parameters import Jobs_monitor_folder
import pipeline_parameters as pp
import search_pipeline as spip
import template_bank.template_module as tm
import auxiliary_functions as af
import simulations.lightcurve_simulation as sim
import utils as ut
from template_bank.template_bank_generation_parameters import E_crit
from file_operations import make_json_safe, save_as_json

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--target_id", type=str, nargs=1, help="KIC number prefix", default="011305996")
parser.add_argument("--period_0", type=str, nargs=1, help="", default="50")
parser.add_argument("--n_periods", type=str, nargs=1, help="", default="3")
parser.add_argument("--job_name", type=str, nargs=1, help="", default="")
parser.add_argument('--saving_global_dir', type=str, nargs=1, help="", default="")
args = parser.parse_args()
target_id = args.target_id
if isinstance(target_id, list) or isinstance(target_id, tuple):
    target_id = target_id[0]
Period_0 = args.period_0
if isinstance(Period_0, list) or isinstance(Period_0, tuple):
    Period_0 = Period_0[0]
Period_0 = float(Period_0)
N_periods = args.n_periods
if isinstance(N_periods, list) or isinstance(N_periods, tuple):
    N_periods = N_periods[0]
N_periods = int(N_periods)

Periods = [Period_0 + i*50. for i in range(N_periods)]

job_name = args.job_name
if isinstance(job_name, list) or isinstance(job_name, tuple):
    job_name = job_name[0]
saving_global_dir = args.saving_global_dir
if isinstance(saving_global_dir, list) or isinstance(saving_global_dir, tuple):
    saving_global_dir = saving_global_dir[0]

# prefix = target_id[:4]  # Extracting the prefix from the target_id
# last_digit = target_id[-1]  # Extracting the last digit from the target_id
# efficiency_output_folder_prefix_last_digit = os.path.join(Efficiency_output_folder, prefix, last_digit)
# saving_dir = efficiency_output_folder_prefix_last_digit

Saving_json_injection_postfix = '_injections_radii.json'

Bright_candidate_mes_here = 7.5
Bright_candidate_ses_here = 4.0
# -> We do not want to leave also KOIs that for our pipeline are large signals, we want to probe the efficiency without them

#%%

# ######################################################################################################################
# INJECTIONS
# ######################################################################################################################


# --------------------------------------------------------------------------------------------
rp_re_injections = np.arange(0.5, 5.51, 0.25)
snr_min_injected = 5.5  # If smaller than this, do not inject because it will for sure be undetectable
snr_max_injected = 15.  # We assume if there was such a signal, Kepler would detect it
snr_max_1_injected = 7.5  # I do not want to scale these with period, let it be uniform. 6.5 was the outlier cut, so let it be this
# Above this snr_1, we should not search because the pipeline will mask this as outliers. We assume that if there was such a signal,
# Kepler would have already found it.
# --------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------
def get_all_scores_inj(target_id,
                       per_inj=None,
                       snr_max_1_injected=snr_max_1_injected,
                       snr_min_injected=snr_min_injected,
                       snr_max_injected=snr_max_injected,
                       rp_re_injections=rp_re_injections,
                       saving_dict_file=None,
                       data_location=Data_location,
                       output_location=None,
                       scramble=True, seed=None,
                       save_json=True,
                       n_injections_per_rp=1,
                       keys_saving_one_time=(),
                       keys_saving_per_injection=()):
    target_id = str(target_id).rjust(9, '0')
    targ = target_class.KeplerTarget(target_id=target_id,
                                     data_location=data_location,
                                     output_location=output_location,
                                     load_pickled_attributes=False,
                                     problems_folder=None)
    targ_rp_estimation = copy.deepcopy(targ)  # -> will use this later

    rp_rs_injections = np.array(rp_re_injections) / (targ.stellar_radius * pp.R_sun_R_e)

    # Will take times, fluxes, masks from here:
    targ.klc = spip.KeplerLightCurve(target_id=targ.target_id, get_data=True,
                                     data_location=targ.data_location, m_1_3_r_s=targ.m_1_3_r_s,
                                     output_location=targ.output_location)
    # If there is a need to mask koi (checking it here), we mask it:
    if targ.is_koi:  # Masking koi planets is only possible if we did not scramble! So we selected stars not to be kois
        targ.mask_koi_planet(modify_self_klc=True, return_durations_transit_times=False,
                             mask_candidates=True,
                             mask_false_positives=True,
                             mask_bright_candidates=True,
                             bright_candidate_mes=Bright_candidate_mes_here,
                             bright_candidate_ses=Bright_candidate_ses_here,
                             avoid_period=None,
                             avoid_time_first=None, dp_avoid=0.002, dt_avoid=0.04)
    tms_0 = copy.deepcopy(targ.klc.times)
    flxs_0 = copy.deepcopy(targ.klc.fluxes)
    for q in range(len(flxs_0)):
        flxs_0[q][~targ.klc.masks[q]] = np.nan  # Applying masks

    per_inj_0 = per_inj
    u = targ.limb_darkening_coefs
    if u is None:
        raise ValueError("We need limb darkening coefficients!")
        # u = pp.Default_limb_darkening_coefs

    # Warning: in this estimation, circular and edge on orbit is assumed
    rp_rs_min, rp_rs_max, wf_fd, n_quarters = spip.get_rp_min_max(targ=targ_rp_estimation, period_inj=per_inj,
                                                                  snr_max_1_injected=snr_max_1_injected,
                                                                  snr_max_full_injected=snr_max_injected, snr_min_injected=snr_min_injected,
                                                                  data_location=Data_location, output_location=None, return_wf_fd=True)
    rp_re_min = rp_rs_min * targ.stellar_radius * pp.R_sun_R_e
    rp_re_max = rp_rs_max * targ.stellar_radius * pp.R_sun_R_e
    stellar_radius = targ.stellar_radius  # needed for dict_results, do not delete!

    dict_results = {}
    for key in keys_saving_one_time:
        val = locals()[key]
        if not hasattr(val, '__len__') and val is not None:
            val = float(val)
        dict_results[key] = val

    injections_made = 0
    for i_rp_inj, rp_rs_inj in enumerate(rp_rs_injections):
        if (rp_rs_inj < rp_rs_min):  #  or (rp_rs_inj > rp_rs_max):
            pass
        else:
            for i_injection in range(n_injections_per_rp):
                # Making a bit of freedom for the period to make sure there is no template sampling bias
                rp_re_inj = rp_rs_inj * targ.stellar_radius * pp.R_sun_R_e
                per_inj = per_inj_0 + np.random.rand() * 1.
                a_inj = pp.get_a_from_p(period=per_inj, m_1_3_r_s=targ.m_1_3_r_s)
                t = tm.time(t_tot=(256 + 1) * tm.dt_lc, parity='odd')[1:]  # Making an even points number but odd parity

                norm_flux = 0
                inc_inj = None
                ecc_inj = None
                w_inj = None
                n_trial = 0
                n_trials_max = 100
                while (np.isclose(norm_flux, 0) and n_trial < n_trials_max):
                    n_trial += 1
                    e_max = min(1 - 2 / a_inj, E_crit)
                    ecc_inj = ut.get_uniform_random_sequence(0, e_max, n=1)[0]
                    w_inj = ut.get_uniform_random_sequence(0, 360, n=1)[0]
                    cos_i_max = ut.get_cos_i_max(a=a_inj, ecc=ecc_inj, w=w_inj, overshoot_factor=1.)
                    inc_inj = np.arccos(ut.get_uniform_random_sequence(0, cos_i_max, n=1)[0]) * 180. / np.pi

                    flux_obs = 1. - tm.flux_par(t=t, params=None, per=per_inj, rp=rp_rs_inj, a=a_inj, inc=inc_inj, ecc=ecc_inj, w=w_inj,
                                                u1=u[0],
                                                u2=u[1], t0=0, supersample_factor=20, exp_time=tm.dt_lc)
                    norm_flux = np.linalg.norm(flux_obs)
                    snr_est, snr_1_est = af.get_predicted_snr_flux(flux_model=flux_obs, wf_fds=None, period=per_inj, dt_lc=tm.dt_lc,
                                                                   renormalize_rp_rs=False,
                                                                   depth_factor=None, rp_rs=None, wf_fd=wf_fd, n_quarters=n_quarters,
                                                                   include_detrending=True, nperseg_psd=128, return_snr_1=True)
                if np.isclose(norm_flux, 0):
                    raise ValueError(f"Could not generate a non-zero flux model after {n_trials_max} trials!" +
                                     f"Something is wrong with the parameters. period: {per_inj}, a: {a_inj}," +
                                     f" ecc: {ecc_inj}, w: {w_inj}, inc: {inc_inj}")

                seed = int(per_inj * a_inj * rp_rs_inj * ecc_inj * w_inj * (1. + i_injection) * stellar_radius) % (2 ** 32)
                phase_inj = np.random.uniform(0, float(per_inj))

                # tms, flxs = af.get_data_fun(target_id=targ.target_id, location=targ.data_location)
                tms = copy.deepcopy(tms_0)
                flxs = copy.deepcopy(flxs_0)

                # Warning! We scramble to destroy all possible signal from before (KOI for example)
                if scramble:
                    flxs, tms = spip.scramble_fluxes_by_quarters(fluxes=flxs, times=tms, seed=seed)

                first_transit_time_inj = np.nanmin(tms[0]) + phase_inj

                flxs_inj = sim.inject_planet_to_data(times=tms, fluxes=flxs, period=per_inj, first_transit_center=first_transit_time_inj,
                                                     rp=rp_rs_inj, a=a_inj, inc=inc_inj, ecc=ecc_inj, w=w_inj, u1=u[0], u2=u[1],
                                                     supersample_factor=20, return_template=False)

                targ.klc = spip.KeplerLightCurve(target_id=targ.target_id, times=tms, fluxes=flxs_inj, get_data=False,
                                                 data_location=targ.data_location, m_1_3_r_s=targ.m_1_3_r_s,
                                                 output_location=targ.output_location)

                # masked_dur = 1.5 * tm.Durations[-1]
                # targ.klc.mask_ephemeris(period=targ.best_per, durations=masked_dur, transit_times=targ.best_ftt)
                # # Mask the suspected real transit. Warning, can kill some of injected signal
                targ.klc.condition_data()
                targ.klc.condition_templates()
                targ.klc.detect_single_transits(apply_veto=True, gaussianize=True)
                targ.klc.connect_quarters()
                targ.klc.delete_irrelevant()  # For memory
                targ.klc.interleave_shifts(delete_fulls=True)

                targ.set_periodicity_search_parameters(force_overwrite=False)
                periods_in_chunks = targ.klc.make_periods_chunks(p_min=targ.p_min, p_max=targ.p_max, duty_cycle=targ.duty_cycle,
                                                                 per_phases_per_chunk=targ.per_phases_per_chunk,
                                                                 dt=targ.klc.dt_days, t_mission=targ.klc.t_mission)
                closest_chunk, _ = ut.find_closest_chunk(periods_in_chunks, per_inj, overlap_bins=0)
                periods_to_search = closest_chunk
                targ.calculate_baseline_integral_score_rate()

                targ.klc.delete_mes()
                targ.klc.periodicity_search(p_min=None, p_max=None, periods=periods_to_search,
                                            delete_full_stats=False, force_interleave_shifts=True,
                                            delete_periodic_interleaved=False,
                                            save_uncorrected_periodic=True, delete_non_marginalized=False,
                                            overlap_period_bins=spip.P_bins_overlap)

                targ.klc.get_best_trigger(apply_veto_mes=True, in_gaussianized=False, save_veto_masks=True,
                                          log_baseline_integral_score_rate=targ.log_baseline_int_score_rate, minimal_trackable_score=5)
                targ.klc.get_best_trigger(apply_veto_mes=True, in_gaussianized=True, save_veto_masks=True,
                                          log_baseline_integral_score_rate=targ.log_baseline_int_score_rate, minimal_trackable_score=5)
                targ.klc.make_best_periodic_scores()

                marg_score = targ.klc.best_stat
                int_score = targ.klc.best_int_score
                best_period = targ.klc.best_period
                best_ftt = targ.klc.best_ftt

                if np.isnan(targ.klc.best_template_index):
                    ftt_ind = np.nan
                    per_ind = np.nan
                    cor_score = np.nan
                    uncor_score = np.nan
                    temp_int = np.nan
                else:
                    if targ.klc.best_template_index in targ.klc.interleaved_numbers:
                        ftt_phases = targ.klc._phases_interleaved + targ.klc.tmin
                        uncor_stats = targ.klc.uncorrected_stats_periodic[0]
                        cor_stats = targ.klc.statistics_periodic_interleaved
                        temp_int = targ.klc.best_template_index
                    else:
                        ftt_phases = targ.klc._phases_not_interleaved + targ.klc.tmin
                        uncor_stats = targ.klc.uncorrected_stats_periodic[1]
                        cor_stats = targ.klc.statistics_periodic_not_interleaved
                        temp_int = targ.klc.best_template_index - len(targ.klc.statistics_periodic_interleaved[0])

                    ftt_ind = np.argmin(np.abs(ftt_phases - best_ftt))
                    per_ind = np.argmin(np.abs(targ.klc.periods - best_period))

                    cor_score = (cor_stats[per_ind, temp_int, ftt_ind]) ** 2
                    uncor_score = (uncor_stats[per_ind, temp_int, ftt_ind]) ** 2

                # If we were selecting the best uncorrected:
                min_interl = np.nanmin(targ.klc.uncorrected_stats_periodic[0])
                min_non_interl = np.nanmin(targ.klc.uncorrected_stats_periodic[1])
                if min_interl < min_non_interl:
                    ftt_phases_uncor = targ.klc._phases_interleaved + targ.klc.tmin
                    uncor_stats_uncor = targ.klc.uncorrected_stats_periodic[0]
                    cor_stats_uncor = targ.klc.statistics_periodic_interleaved
                else:
                    ftt_phases_uncor = targ.klc._phases_not_interleaved + targ.klc.tmin
                    uncor_stats_uncor = targ.klc.uncorrected_stats_periodic[1]
                    cor_stats_uncor = targ.klc.statistics_periodic_not_interleaved

                per_ind_uncor = np.nanargmin(np.nanmin(uncor_stats_uncor[:, :, :], axis=(1, 2)))
                temp_int_ind_uncor = np.nanargmin(np.nanmin(uncor_stats_uncor[per_ind_uncor, :, :], axis=-1))
                phas_ind_uncor = np.nanargmin(uncor_stats_uncor[per_ind_uncor, temp_int_ind_uncor, :])
                ftt_uncor = ftt_phases_uncor[phas_ind_uncor]
                cor_score_uncor = (cor_stats_uncor[per_ind_uncor, temp_int_ind_uncor, phas_ind_uncor]) ** 2
                uncor_score_uncor = (uncor_stats_uncor[per_ind_uncor, temp_int_ind_uncor, phas_ind_uncor]) ** 2
                phas_ind_marg_uncor = np.nanargmin(np.abs(targ.klc._phases_not_interleaved + targ.klc.tmin - ftt_uncor))
                marg_score_uncor = targ.klc.stats_periodic_mar_temp[per_ind_uncor, phas_ind_marg_uncor]
                best_period_uncor = targ.klc.periods[per_ind_uncor]
                best_ftt_uncor = ftt_uncor
                # --------------------------------------------------------------------------------------------
                # If we were selecting the best corrected:
                min_interl = np.nanmin(targ.klc.statistics_periodic_interleaved)
                min_non_interl = np.nanmin(targ.klc.statistics_periodic_not_interleaved)
                if min_interl < min_non_interl:
                    ftt_phases_cor = targ.klc._phases_interleaved + targ.klc.tmin
                    uncor_stats_cor = targ.klc.uncorrected_stats_periodic[0]
                    cor_stats_cor = targ.klc.statistics_periodic_interleaved
                else:
                    ftt_phases_cor = targ.klc._phases_not_interleaved + targ.klc.tmin
                    uncor_stats_cor = targ.klc.uncorrected_stats_periodic[1]
                    cor_stats_cor = targ.klc.statistics_periodic_not_interleaved

                per_ind_cor = np.nanargmin(np.nanmin(cor_stats_cor[:, :, :], axis=(1, 2)))
                temp_int_ind_cor = np.nanargmin(np.nanmin(cor_stats_cor[per_ind_cor, :, :], axis=-1))
                phas_ind_cor = np.nanargmin(cor_stats_cor[per_ind_cor, temp_int_ind_cor, :])
                ftt_cor = ftt_phases_cor[phas_ind_cor]
                cor_score_cor = (cor_stats_cor[per_ind_cor, temp_int_ind_cor, phas_ind_cor]) ** 2
                uncor_score_cor = (uncor_stats_cor[per_ind_cor, temp_int_ind_cor, phas_ind_cor]) ** 2
                phas_ind_marg_cor = np.nanargmin(np.abs(targ.klc._phases_not_interleaved + targ.klc.tmin - ftt_cor))
                marg_score_cor = targ.klc.stats_periodic_mar_temp[per_ind_cor, phas_ind_marg_cor]
                best_period_cor = targ.klc.periods[per_ind_cor]
                best_ftt_cor = ftt_cor

                # --------------------------------------------------------------------------------------------
                if save_json:
                    if injections_made == 0:
                        for key in keys_saving_per_injection:
                            dict_results[key] = []
                    else:
                        # Old dict retrieval
                        with open(saving_dict_file, "r") as file:
                            dict_results = json.load(file)

                    for key in keys_saving_per_injection:
                        val = locals()[key]
                        if not isinstance(val, str):
                            val = float(val)
                        dict_results[key].append(val)

                    # Dict saving
                    dict_results = make_json_safe(obj=dict_results)
                    tmp = saving_dict_file + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(dict_results, f, indent=4)
                    os.replace(tmp, saving_dict_file)
                injections_made += 1

                    # with open(saving_dict_file, "w") as file:
                    #     json.dump(dict_results, file, indent=4)  # 'indent=4' makes it pretty-printed
            # --------------------------------------------------------------------------------------------
            # --------------------------------------------------------------------------------------------

            # res = [target_id, per_inj, first_transit_time_inj, rp_inj, uncor_score, cor_score, marg_score, int_score, best_period, best_ftt,
            #        cor_score_uncor, uncor_score_uncor, phas_ind_marg_uncor, marg_score_uncor, best_period_uncor, best_ftt_uncor,
            #        cor_score_cor, uncor_score_cor, phas_ind_marg_cor, marg_score_cor, best_period_cor, best_ftt_cor]
    return None


def injection_run_wrapper(target_id, periods=Periods, saving_global_folder_json=saving_global_dir):
    # # KEYS FOR THE DICT
    keys_one_time = ['target_id', 'snr_max_1_injected', 'snr_min_injected',
                     'snr_max_injected', 'rp_rs_min', 'rp_rs_max', 'rp_re_min', 'rp_re_max',
                     'rp_re_injections', 'stellar_radius']
    keys_injections = ['per_inj', 'a_inj', 'inc_inj', 'ecc_inj', 'w_inj', 'phase_inj', 'rp_rs_inj', 'rp_re_inj',
                       'snr_est', 'snr_1_est', 'first_transit_time_inj', 'seed',
                       'uncor_score', 'cor_score', 'marg_score', 'int_score', 'best_period', 'best_ftt',
                       'cor_score_uncor', 'uncor_score_uncor', 'phas_ind_marg_uncor', 'marg_score_uncor',
                       'best_period_uncor', 'best_ftt_uncor',
                       'cor_score_cor', 'uncor_score_cor', 'phas_ind_marg_cor', 'marg_score_cor', 'best_period_cor', 'best_ftt_cor']
    for period in periods:
        str_period = str(int(np.round(period)))
        saving_file_json = os.path.join(saving_global_folder_json, str_period, target_id[:4], target_id[-1],
                                        target_id + Saving_json_injection_postfix)
        seed = int(target_id) + int(time.time() * 1000000) % (2 ** 25) + int(period)
        get_all_scores_inj(target_id=target_id,
                           per_inj=period,
                           saving_dict_file=saving_file_json,
                           data_location=Data_location,
                           output_location=None,
                           scramble=True, seed=seed,
                           save_json=True,
                           keys_saving_one_time=keys_one_time, keys_saving_per_injection=keys_injections)


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    injection_run_wrapper(target_id, periods=Periods)


# ######################################################################################################################
# report_job_done(job_name=job_name, jobs_monitor_folder=Jobs_monitor_folder)



# ########################################################################################
