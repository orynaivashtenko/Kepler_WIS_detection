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
from locations import Data_location, Injected_LC_radii_folder, Injected_LC_snr_folder, Injected_LC_prefix
# from runfiles_parameters import Jobs_monitor_folder
import pipeline_parameters as pp
import search_pipeline as spip
import template_bank.template_module as tm
import auxiliary_functions as af
import simulations.lightcurve_simulation as sim
import utils as ut
from template_bank.template_bank_generation_parameters import E_crit
from file_operations import make_json_safe, save_as_json
import gzip
import json

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--target_id", type=str, nargs=1, help="KIC number prefix", default="011305996")
parser.add_argument("--job_name", type=str, nargs=1, help="", default="")
parser.add_argument('--saving_global_dir', type=str, nargs=1, help="", default="")
args = parser.parse_args()
target_id = args.target_id
if isinstance(target_id, list) or isinstance(target_id, tuple):
    target_id = target_id[0]

Periods = np.concatenate(([35], np.arange(50, 451, 50)))

job_name = args.job_name
if isinstance(job_name, list) or isinstance(job_name, tuple):
    job_name = job_name[0]

Bright_candidate_mes_here = 7.5
Bright_candidate_ses_here = 4.0
# -> We do not want to leave also KOIs that for our pipeline are large signals, we want to probe the efficiency without them

#%%

# --------------------------------------------------------------------------------------------
rp_re_injections = np.arange(0.5, 5.51, 0.25)
snr_min_injected = 5.5  # If smaller than this, do not inject because it will for sure be undetectable
snr_max_injected = 15.  # We assume if there was such a signal, Kepler would detect it
snr_max_1_injected = 7.5  # I do not want to scale these with period, let it be uniform. 6.5 was the outlier cut, so let it be this
# Above this snr_1, we should not search because the pipeline will mask this as outliers. We assume that if there was such a signal,
# Kepler would have already found it.
# --------------------------------------------------------------------------------------------
# # --------------------------------------------------------------------------------------------
# snr2_approx_injected_array = np.array([60, 70, 80, 100])
# snr_min_injected_array = snr2_approx_injected_array ** 0.5
# snr_max_full_injected_array = (snr2_approx_injected_array + 5) ** 0.5
# N_injections_per_snrs = [5, 5, 5, 1]
# # --------------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------------
def produce_injected_lc(target_id,
                        per_inj=None,
                        snr_max_1_injected=snr_max_1_injected,
                        snr_min_injected=snr_min_injected,
                        snr_max_injected=snr_max_injected,
                        rp_re_injections=rp_re_injections,
                        data_location=Data_location,
                        output_location=None,
                        scramble=True, seed=None,
                        n_injections_per_rp=1,
                        saving_filename_prefix_injected_lc=Injected_LC_prefix,
                        saving_folder_injected_lc=Injected_LC_radii_folder):
    # --------------------------------------------------------------------------------------------
    #%%
    # Producing injected LC
    np.random.seed(seed)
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

    # Producing for fixed radii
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
                tms = [list(tms[q]) for q in range(len(tms))]
                flxs = [list(flxs[q]) for q in range(len(flxs))]
                flxs_inj = [list(flxs_inj[q]) for q in range(len(flxs_inj))]
                data_to_save = {'target_id': target_id,
                                'times': tms,
                                'fluxes': flxs,
                                'fluxes_inj': flxs_inj,
                                'rp_rs_inj': rp_rs_inj,
                                'per_inj': per_inj,
                                'a_inj': a_inj,
                                'inc_inj': inc_inj,
                                'ecc_inj': ecc_inj,
                                'w_inj': w_inj,
                                'snr_est': snr_est,
                                'snr_1_est': snr_1_est,
                                'ftt_inj': first_transit_time_inj,
                                'u_inj': list(u),
                                'scrambled': scramble,
                                'snr_max_1_injected': snr_max_1_injected,
                                'snr_max_injected': snr_max_injected,
                                'snr_min_injected': snr_min_injected,
                                'rp_re_min': rp_re_min,
                                'rp_re_max': rp_re_max,
                                'stellar_radius': stellar_radius,
                                'seed': seed}

                str_period = str(int(np.round(per_inj)))
                # saving_filename = saving_filename_prefix_injected_lc + '_p_' + str_period + '_' + str(
                #     i_rp_inj) + '_' + str(i_injection) + '.json.gz'
                # saving_folder_injected_lc_tid = os.path.join(saving_folder_injected_lc, target_id[:4], target_id)
                # if not os.path.isdir(saving_folder_injected_lc_tid):
                #     os.makedirs(saving_folder_injected_lc_tid, mode=0o777)
                # saving_file = os.path.join(saving_folder_injected_lc_tid, saving_filename)
                # with gzip.open(saving_file, "wt", encoding="utf-8") as f:
                #     json.dump(data_to_save, f)

    # # Producing for fixed SNR:
    # for i_snr, snr2_approx_injected in enumerate(snr2_approx_injected_array):
    #     n_injections = n_injections_per_snrs[i_snr]
    #     snr_min_injected = snr_min_injected_array[i_snr]
    #     snr_max_full_injected = snr_max_full_injected_array[i_snr]
    #
    #     rp_min, rp_max = get_rp_min_max(targ=targ_rp_estimation, period_inj=per_inj, snr_max_1_injected=snr_max_1_injected,
    #                                     snr_max_full_injected=snr_max_full_injected, snr_min_injected=snr_min_injected,
    #                                     data_location=Data_location, output_location=None)
    #     rp_generation = 0.02
    #     u = targ.limb_darkening_coefs
    #     if u is None:
    #         u = pp.Default_limb_darkening_coefs
    #
    #     rp_inj = rp_min
    #     for i_injection in range(n_injections):
    #         # Making a bit of freedom for the period to make sure there is no template sampling bias
    #         per_inj = per_inj_0 + np.random.rand() * 1.
    #         a_inj = pp.get_a_from_p(period=per_inj, m_1_3_r_s=targ.m_1_3_r_s)
    #         t = tm.time(t_tot=(256 + 1) * tm.dt_lc, parity='odd')[1:]  # Making an even points number but odd parity
    #
    #         norm_flux = 0
    #         inc_inj = None
    #         ecc_inj = None
    #         w_inj = None
    #         while np.isclose(norm_flux, 0):
    #             e_max = min(1 - 2 / a_inj, E_crit)
    #             ecc_inj = ut.get_uniform_random_sequence(0, e_max, n=1)[0]
    #             w_inj = ut.get_uniform_random_sequence(0, 360, n=1)[0]
    #             cos_i_max = ut.get_cos_i_max(a=a_inj, ecc=ecc_inj, w=w_inj, overshoot_factor=1.)
    #             inc_inj = np.arccos(ut.get_uniform_random_sequence(0, cos_i_max, n=1)[0]) * 180. / np.pi
    #
    #             flux_obs = 1. - tm.flux_par(t=t, params=None, per=per_inj, rp=rp_generation, a=a_inj, inc=inc_inj, ecc=ecc_inj, w=w_inj,
    #                                         u1=u[0], u2=u[1], t0=0, supersample_factor=20, exp_time=tm.dt_lc)
    #             norm_flux = np.linalg.norm(flux_obs)
    #
    #         seed = int(per_inj * a_inj * rp_inj * ecc_inj * w_inj) % (2 ** 32)
    #         phase_inj = np.random.uniform(0, float(per_inj))
    #
    #         # tms, flxs = af.get_data_fun(target_id=targ.target_id, location=targ.data_location)
    #         tms = copy.deepcopy(tms_0)
    #         flxs = copy.deepcopy(flxs_0)
    #
    #         # Warning! We scramble to destroy all possible signal from before (KOI for example)
    #         if scramble:
    #             flxs, tms = scramble_fluxes_by_quarters(fluxes=flxs, times=tms, seed=seed)
    #
    #         first_transit_time_inj = np.nanmin(tms[0]) + phase_inj
    #
    #         flxs_inj = sim.inject_planet_to_data(times=tms, fluxes=flxs, period=per_inj, first_transit_center=first_transit_time_inj,
    #                                              rp=rp_inj, a=a_inj, inc=inc_inj, ecc=ecc_inj, w=w_inj, u1=u[0], u2=u[1],
    #                                              supersample_factor=20, return_template=False)
    # --------------------------------------------------------------------------------------------
    #%%

    tce = tce_class.WisTCE(target_id=Target_id,
                           output_location=Output_location, data_location=Data_location,
                           target_pixels_location=Target_pixels_location,
                           load_pickled_attributes=False, load_target_attributes=False)
    # tce.unpickle_small_attributes(load_target_attributes=True, overwrite_existing_by_target=True,
    #                               overwrite_location_parameters=False)
    tce.run_all_checks_exclusive(print_message_to_history=True, save_byproducts_to_file=True,
                                 produce_plots=True, no_show=True, save_plots=True,
                                 update_pickling=True, enforce_all_checks=True)
    tce.pickle_small_attributes()
    tce.print_dict_file()

    return None


def injection_run_wrapper(target_id, periods=Periods):
    for period in periods:
        seed = int(target_id) + int(time.time() * 1000000) % (2 ** 25) + int(period)
        produce_injected_lc(target_id=target_id,
                            per_inj=period,
                            data_location=Data_location,
                            output_location=None,
                            scramble=True, seed=seed)

# ----------------------------------------------------------------------------------------------------------------------

# tce = tce_class.WisTCE(target_id=Target_id,
#                                output_location=Output_location, data_location=Data_location,
#                                target_pixels_location=Target_pixels_location,
#                                load_pickled_attributes=False, load_target_attributes=False)
# tce.unpickle_small_attributes(load_target_attributes=True, overwrite_existing_by_target=True,
#                               overwrite_location_parameters=False)
# tce.run_all_checks_exclusive(print_message_to_history=True, save_byproducts_to_file=True,
#                              produce_plots=True, no_show=True, save_plots=True,
#                              update_pickling=True, enforce_all_checks=True)
# tce.pickle_small_attributes()
# tce.print_dict_file()
#
# if tce.is_good_pre_filtering is True:
#     # copy_trigger_between_files(target_id=Target_id, source_file=pp.Threshold_crossing_list_file,
#     #                            destination_file=pp.Triggers_for_slides_injections_file)
#     copy_trigger_between_files(target_id=Target_id, source_file=Threshold_crossing_list_file,
#                                destination_file=Triggers_prefiltered_file)
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    injection_run_wrapper(target_id, periods=Periods)

# ########################################################################################
