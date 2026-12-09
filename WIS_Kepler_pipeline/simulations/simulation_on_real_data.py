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
import gzip
import copy
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
import target_class
import tce_class
from locations import Data_location, Injected_LC_radii_folder, Injected_LC_snr_folder, Injected_LC_prefix, Target_pixels_location
import locations as locs
# from runfiles_parameters import Jobs_monitor_folder
import pipeline_parameters as pp
import search_pipeline as spip
import template_bank.template_module as tm
import auxiliary_functions as af
import simulations.lightcurve_simulation as sim
import utils as ut
from template_bank.template_bank_generation_parameters import E_crit
from file_operations import make_json_safe, save_as_json

# Bright_candidate_mes_here = 7.5
# Bright_candidate_ses_here = 4.0
# # -> We do not want to leave also KOIs that for our pipeline are large signals, we want to probe the efficiency without them
#
# #%%
#
# # --------------------------------------------------------------------------------------------
# rp_re_injections = np.arange(0.5, 5.51, 0.25)
# snr_min_injected = 5.5  # If smaller than this, do not inject because it will for sure be undetectable
# snr_max_injected = 15.  # We assume if there was such a signal, Kepler would detect it
# snr_max_1_injected = 7.5  # I do not want to scale these with period, let it be uniform. 6.5 was the outlier cut, so let it be this
# # Above this snr_1, we should not search because the pipeline will mask this as outliers. We assume that if there was such a signal,
# # Kepler would have already found it.
# # --------------------------------------------------------------------------------------------
# # # --------------------------------------------------------------------------------------------
# # snr2_approx_injected_array = np.array([60, 70, 80, 100])
# # snr_min_injected_array = snr2_approx_injected_array ** 0.5
# # snr_max_full_injected_array = (snr2_approx_injected_array + 5) ** 0.5
# # N_injections_per_snrs = [5, 5, 5, 1]
# # --------------------------------------------------------------------------------------------


def produce_injected_lcs(target_id,
                         per_inj,
                         snr_max_1_injected,
                         snr_min_injected,
                         snr_max_injected,
                         rp_re_injections,
                         data_location,
                         bright_candidate_mes,
                         bright_candidate_ses,
                         saving_folder_injected_lc,
                         saving_filename_prefix_injected_lc,
                         output_location=None,
                         scramble=True, seed=None,
                         n_injections_per_rp=1,
                         write_to_file=False,
                         preserve_prefix_tid_structure_for_writing=True,
                         return_data=False):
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
                                     output_location=targ.output_location, remove_zeroth_quarter=True, remove_quarter_17=True)
    # If there is a need to mask koi (checking it here), we mask it:
    if targ.is_koi:  # Masking koi planets is only possible if we did not scramble! So we selected stars not to be kois
        targ.mask_koi_planet(modify_self_klc=True, return_durations_transit_times=False,
                             mask_candidates=True,
                             mask_false_positives=True,
                             mask_bright_candidates=True,
                             bright_candidate_mes=bright_candidate_mes,
                             bright_candidate_ses=bright_candidate_ses,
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

    datas_to_save = None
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
                                'fluxes': flxs_inj,
                                'fluxes_no_inj': flxs,
                                'rp_rs_inj': rp_rs_inj,
                                'rp_re_inj':rp_re_inj,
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
                if return_data:
                    if datas_to_save is None:
                        datas_to_save = []
                    datas_to_save.append(data_to_save)
                if write_to_file:
                    if preserve_prefix_tid_structure_for_writing:
                        saving_folder_injected_lc_tid = af.get_correct_tid_folder(
                            target_id=target_id, location=saving_folder_injected_lc,
                            allow_creation=True, with_prefix_folder=True)
                    else:
                        saving_folder_injected_lc_tid = os.path.join(saving_folder_injected_lc, target_id[:4], target_id)
                        if not os.path.isdir(saving_folder_injected_lc_tid):
                            os.makedirs(saving_folder_injected_lc_tid, mode=0o777)
                    str_period = str(int(np.round(per_inj)))
                    saving_filename = saving_filename_prefix_injected_lc + '_p_' + str_period + '_' + str(
                        i_rp_inj) + '_' + str(i_injection) + '.json.gz'
                    saving_file = os.path.join(saving_folder_injected_lc_tid, saving_filename)
                    with gzip.open(saving_file, "wt", encoding="utf-8") as f:
                        json.dump(data_to_save, f)
    if return_data:
        return datas_to_save
    else:
        return None


def get_scrambled_target_pixels(target_id, downloaded_tpf_folder,
                                scrambled_tpf_folder,
                                scrabmling_inds, masks_to_nan=None,
                                remove_zeroth_quarter=True, remove_quarter_17=True):
    af.download_target_pixel_files(target_id=target_id, saving_folder=downloaded_tpf_folder)
    times, tps, aperture_masks = af.get_target_pixel_data_fun(
        target_id=target_id, data_folder=downloaded_tpf_folder,
        remove_zeroth_quarter=remove_zeroth_quarter, remove_quarter_17=remove_quarter_17, return_aperture_masks=True, dtype=np.float64)
    scrambled_tpf_folder



Output_inj_scr_radii_folder = os.path.join(pp.Run_outputs_folder, 'output_inj_scr_' + pp.Run_name)
best_periodic_scores_filename_postfix = pp.Best_periodic_scores_filename_postfix
Injected_lc_parameters_filename = 'injected_lc_parameters.json'

Bright_candidate_mes_here = 7.5
Bright_candidate_ses_here = 4.0
per_inj = 50.
Snr_max_1_injected = 6.
Snr_min_injected = 5.5
Snr_max_injected = 1000
Rp_re_injections = [4.]
Target_id = '000757450'

tid_injected_LC_radii_folder = os.path.join(Injected_LC_radii_folder, Target_id[:4], Target_id)
os.system('rm -rf ' + tid_injected_LC_radii_folder + '/*')

produce_injected_lcs(target_id=Target_id,
                     per_inj=per_inj,
                     snr_max_1_injected=Snr_max_1_injected,
                     snr_min_injected=Snr_min_injected,
                     snr_max_injected=Snr_max_injected,
                     rp_re_injections=Rp_re_injections,
                     data_location=Data_location,
                     bright_candidate_mes=Bright_candidate_mes_here,
                     bright_candidate_ses=Bright_candidate_ses_here,
                     saving_folder_injected_lc=Injected_LC_radii_folder,
                     saving_filename_prefix_injected_lc=Injected_LC_prefix,
                     output_location=None,
                     scramble=True, seed=None,
                     n_injections_per_rp=1,
                     write_to_file=True,
                     preserve_prefix_tid_structure_for_writing=True,
                     return_data=False)


def run_focused_search_on_injected_lc(target_id, per_inj,
                                      sim_data_location=Injected_LC_radii_folder,
                                      sim_output_location=Output_inj_scr_radii_folder,
                                      injected_lc_parameters_filename=Injected_lc_parameters_filename):

    target_id = str(target_id).rjust(9, '0')
    targ = target_class.KeplerTarget(target_id=target_id,
                                     data_location=sim_data_location,
                                     output_location=sim_output_location,
                                     load_pickled_attributes=False,
                                     problems_folder=None)

    targ.klc = spip.KeplerLightCurve(target_id=targ.target_id, times=None, fluxes=None, get_data=True,
                                     data_location=targ.data_location, m_1_3_r_s=targ.m_1_3_r_s,
                                     output_location=targ.output_location, remove_zeroth_quarter=False, remove_quarter_17=False)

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

    best_candidates_concat = [np.array(targ.klc.best_periodic_scores_data, dtype=object)]
    targ.find_best_trigger_from_per_chunks(best_candidates_concat=best_candidates_concat)

    # --------------------------------------------------------------------------------------------
    # Additionally, let us save uncorrected scores, just so we have them - why not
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
    # --------------------------------------------------------------------------------------------

    targ.cor_score = cor_score
    targ.uncor_score = uncor_score
    targ.per_ind_uncor = per_ind_uncor
    targ.temp_int_ind_uncor = temp_int_ind_uncor
    targ.phas_ind_uncor = phas_ind_uncor
    targ.ftt_uncor = ftt_uncor
    targ.cor_score_uncor = cor_score_uncor
    targ.uncor_score_uncor = uncor_score_uncor
    targ.phas_ind_marg_uncor = phas_ind_marg_uncor
    targ.marg_score_uncor = marg_score_uncor
    targ.best_period_uncor = best_period_uncor
    targ.best_ftt_uncor = best_ftt_uncor
    targ.per_ind_cor = per_ind_cor
    targ.temp_int_ind_cor = temp_int_ind_cor
    targ.phas_ind_cor = phas_ind_cor
    targ.ftt_cor = ftt_cor
    targ.cor_score_cor = cor_score_cor
    targ.uncor_score_cor = uncor_score_cor
    targ.phas_ind_marg_cor = phas_ind_marg_cor
    targ.marg_score_cor = marg_score_cor
    targ.best_period_cor = best_period_cor
    targ.best_ftt_cor = best_ftt_cor

    file_path = af.get_saving_file_path(output_location=targ.output_location, target_id=targ.target_id,
                                        filename_postfix=best_periodic_scores_filename_postfix, file_format='npy')
    np.save(file_path, np.array(best_candidates_concat, dtype=object), allow_pickle=True)
    targ.pickle_small_attributes()
    targ.print_dict_file()

    # ---------------------------------------------------------------------------------------------
    # Saving injection parameters:
    filn = os.listdir(targ.data_location)[0]
    file_to_open = os.path.join(targ.data_location, filn)
    with gzip.open(file_to_open, "rt", encoding="utf-8") as f:
        data_loaded = json.load(f)

    dict_to_save = {}
    for key in data_loaded.keys():
        if key not in ['times', 'fluxes', 'fluxes_no_inj']:
            dict_to_save[key] = data_loaded[key]
    with open(os.path.join(targ.output_location, injected_lc_parameters_filename), "w") as f:
        json.dump(make_json_safe(dict_to_save), f, indent=4)
    del targ
    # ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------
# Post-processing veto
# ---------------------------------------------------------------------------------------------

tce = tce_class.WisTCE(target_id=Target_id,
                       output_location=Output_inj_scr_radii_folder,
                       data_location=Injected_LC_radii_folder,
                       target_pixels_location=Target_pixels_location,
                       load_pickled_attributes=False, load_target_attributes=False)
# ---------------------------------
prefixes_to_clean = [
    locs.Dict_tce_txt_filename_postfix,
    locs.Pickle_tce_small_attributes_filename_postfix,
    locs.Folded_binned_wh_flux_model_even_odd_filename_postfix,
    locs.Periodic_stats_centroid_y_filename_postfix,
    locs.Connected_stats_centroid_y_filename_postfix,
    locs.Periodic_stats_centroid_x_filename_postfix,
    locs.Connected_stats_centroid_x_filename_postfix,
    locs.Periodic_stats_bg_pixels_filename_postfix,
    locs.Connected_stats_bg_pixels_filename_postfix,
    locs.Periodic_stats_star_pixels_filename_postfix,
    locs.Connected_stats_star_pixels_filename_postfix,
    locs.Fold_residuals_flux_td_chi_filename_postfix,
    locs.Folded_binned_flux_template_filename_postfix,
    locs.Mf_scores_residuals_filename_postfix,
    locs.Fold_residuals_flux_fd_chi2_filename_postfix
]
for ff in os.listdir(tce.output_location):
    for prefix in prefixes_to_clean:
        if prefix in ff:
            os.remove(os.path.join(tce.output_location, ff))
# Clean the pickle file to make sure we run from scratch:
# file_path_unpickling = get_saving_file_path(output_location=tce.output_location, target_id=tce.target_id,
#                                             filename_postfix=Pickle_tce_small_attributes_filename_postfix,
#                                             file_format='pickle')
# if os.path.exists(file_path_unpickling):
#     os.remove(file_path_unpickling)
# ---------------------------------
tce.unpickle_small_attributes(load_target_attributes=True, overwrite_existing_by_target=True,
                              overwrite_location_parameters=False)
tce.run_all_checks_exclusive(print_message_to_history=True, save_byproducts_to_file=True,
                             produce_plots=True, no_show=True, save_plots=True,
                             update_pickling=True, enforce_all_checks=True)
tce.pickle_small_attributes()
tce.print_dict_file()
