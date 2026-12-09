#!/usr/bin/env python3

import os

os.environ["OMP_NUM_THREADS"] = "1"  #
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"  #
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
import tce_class
from pipeline_parameters import (Threshold_crossing_list_file, Triggers_prefiltered_file,
                                 Output_location, Data_location, Target_pixels_location,
                                 Score_candidate_postprocess, Per_min_candidate)

core_file, ext = os.path.splitext(Triggers_prefiltered_file)
Triggers_additional_prefiltered_file = core_file + '_additional' + ext
# from locations import Pickle_tce_small_attributes_filename_postfix
import locations as locs
from runfiles_parameters import Error_list_file, Jobs_monitor_folder, Run_jobs_outputs_folder
from file_operations import report_job_done
from trigger_functions import copy_trigger_between_files, Indices_dict, get_trigger_from_target_id, load_triggers_unique
from auxiliary_functions import get_saving_file_path
import traceback
import datetime

# import argparse
#
# parser = argparse.ArgumentParser()
# parser.add_argument("--target_id", type=str, nargs=1, help="KIC number", default="003097222")
# parser.add_argument("--job_name", type=str, nargs=1, help="name of the job to report", default="003097222")
# args = parser.parse_args()
# Target_id = args.target_id[0]
# job_name = args.job_name[0]
job_name = 'additional_pre_filtered_tids'

# (target_ids_0_15, integral_scores_0_15, stats_0_15, pers_0_15, ftts_0_15,
#  gauss_stats_0_15, templates_0_15) \
triggers_main_search = load_triggers_unique(file=Threshold_crossing_list_file)

# Taking the trigger values for the score and the period
tids_main_search = triggers_main_search[Indices_dict['target_id']]
int_scores_main_search = triggers_main_search[Indices_dict['int_score']]
periods_main_search = triggers_main_search[Indices_dict['per']]
#
# trigger_main_search = get_trigger_from_target_id(Target_id, trigger_list_file=Threshold_crossing_list_file)
# int_score_search = float(trigger_main_search[Indices_dict['int_score']])
# per_search = float(trigger_main_search[Indices_dict['per']])
for i_trig in range(len(tids_main_search)):
    target_id = tids_main_search[i_trig]
    int_score_search = float(int_scores_main_search[i_trig])
    per_search = float(periods_main_search[i_trig])

    # Only if the score and the period are good enough for postprocessing, do the postprocessing:
    if int_score_search >= Score_candidate_postprocess and per_search >= Per_min_candidate:
        try:
            tce = tce_class.WisTCE(target_id=target_id,
                                   output_location=Output_location, data_location=Data_location,
                                   target_pixels_location=Target_pixels_location,
                                   load_pickled_attributes=False, load_target_attributes=False)
            # ---------------------------------
            # prefixes_to_clean = [
            #     locs.Dict_tce_txt_filename_postfix,
            #     locs.Pickle_tce_small_attributes_filename_postfix,
            #     locs.Folded_binned_wh_flux_model_even_odd_filename_postfix,
            #     locs.Periodic_stats_centroid_y_filename_postfix,
            #     locs.Connected_stats_centroid_y_filename_postfix,
            #     locs.Periodic_stats_centroid_x_filename_postfix,
            #     locs.Connected_stats_centroid_x_filename_postfix,
            #     locs.Periodic_stats_bg_pixels_filename_postfix,
            #     locs.Connected_stats_bg_pixels_filename_postfix,
            #     locs.Periodic_stats_star_pixels_filename_postfix,
            #     locs.Connected_stats_star_pixels_filename_postfix,
            #     locs.Fold_residuals_flux_td_chi_filename_postfix,
            #     locs.Folded_binned_flux_template_filename_postfix,
            #     locs.Mf_scores_residuals_filename_postfix,
            #     locs.Fold_residuals_flux_fd_chi2_filename_postfix
            # ]
            # for ff in os.listdir(tce.output_location):
            #     for prefix in prefixes_to_clean:
            #         if prefix in ff:
            #             os.remove(os.path.join(tce.output_location, ff))
            # ---------------------------------
            tce.unpickle_small_attributes(load_target_attributes=True, overwrite_existing_by_target=True,
                                          overwrite_location_parameters=False)
            # tce.run_all_checks_exclusive(print_message_to_history=True, save_byproducts_to_file=True,
            #  produce_plots=True, no_show=True, save_plots=True,
            #  update_pickling=True, enforce_all_checks=True)
            # tce.pickle_small_attributes()
            # tce.print_dict_file()
            if tce.is_good_pre_filtering is None:
                raise ValueError(f"tce.is_good_pre_filtering is None for target {target_id}")
            final_was_bad = not tce.is_good_pre_filtering
            the_rest_is_good = (
                    (not tce.too_few_valid_transits)
                    and (not tce.is_bad_seasons)
                    and (not tce.is_period_short)  # Warning: this was added on Nov 24 2024, after search run 12
                    and (not tce.is_bad_fold_residuals)
                    and (not tce.is_bad_bg_pixels)
                    and (not tce.is_bad_fold_residuals_parts)
                    and (not tce.is_bad_even_odd_ampl))
            # tce.is_bad_seasons is also removed, but it did not vet uniquely any candidate (there was always another test that was bad)

            periodicity_is_really_bad = tce.is_bad_periodicity and (
                        ('v ' in tce.bad_periodicity_reasons) or ('k ' in tce.bad_periodicity_reasons))

            if not tce.is_good_pre_filtering:  # checking ones that did not pass the full test before
                if the_rest_is_good and (not periodicity_is_really_bad):
                    copy_trigger_between_files(target_id=target_id, source_file=Threshold_crossing_list_file,
                                               destination_file=Triggers_additional_prefiltered_file)

        except Exception as exc:
            tb = sys.exc_info()
            list_str_exc = traceback.format_exception(exc, value=tb[1], tb=tb[2])
            with open(Error_list_file, 'a') as err_list_fil:
                print(target_id, file=err_list_fil)
                print(datetime.datetime.now(), file=err_list_fil)
                for str_exc in list_str_exc:
                    print(str_exc.strip(), file=err_list_fil)
                print('', file=err_list_fil)
    with open(os.path.join(Run_jobs_outputs_folder, 'additional_pre_filtering_counter.txt'), 'w') as counter_file:
        print(i_trig, len(tids_main_search), file=counter_file)
# report_job_done(job_name=job_name, jobs_monitor_folder=Jobs_monitor_folder, str_to_add='')

# runfile_vetting_efficiency_radii.py

