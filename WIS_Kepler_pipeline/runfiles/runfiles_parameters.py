#!/usr/bin/env python3

import os
os.environ["OMP_NUM_THREADS"] = "1"  #
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"  #
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from pipeline_parameters import Run_name, Run_technical_folder


Run_files_folder = os.path.dirname(__file__)
Core_folder = Run_technical_folder
Run_jobs_outputs_folder = os.path.join(Core_folder, 'hpc')

Job_files_folder = os.path.join(Run_jobs_outputs_folder, 'jobs')
Submitted_jobs_folder = os.path.join(Run_jobs_outputs_folder, 'submitted_jobs')
Failed_jobs_folder = os.path.join(Run_jobs_outputs_folder, 'failed_jobs')
Output_files_folder = os.path.join(Run_jobs_outputs_folder, 'outputfiles')
Error_files_folder = os.path.join(Run_jobs_outputs_folder, 'errorfiles')
Output_stars_folder = os.path.join(Run_jobs_outputs_folder, 'outputs_stars')
Injection_detection_jobs_folder = os.path.join(Run_jobs_outputs_folder, 'injection_detection_jobs')
Jobs_monitor_folder = os.path.join(Run_jobs_outputs_folder, 'jobs_monitor')

Error_list_file = os.path.join(Run_jobs_outputs_folder, 'error_list.txt')
List_of_failed_jobs_file = os.path.join(Run_jobs_outputs_folder, 'failed_jobs_list.txt')
List_of_success_jobs_file = os.path.join(Run_jobs_outputs_folder, 'success_jobs_list.txt')

# Queue_submit = 'physics-short'  # 'risk'
Queue_submit = 'short'  # 'physics-short'  # 'risk'  # '"short medium risk"'  # dynamic queue submission
Queue_submit_main_search = 'medium'
Queues_check = ['all']  # in dynamic queue submission, im not sure what it does to the names so i just check all
# ['short', 'medium']  # check these queues in launch manager
Mem_per_job_gb = '3.9'
Mem_per_job_pre_filtering_gb = '1.9'

Pre_search_runfile_filename = 'runfile_pre_search_filtering.py'
Slides_runfile_filename = 'runfile_timeslides.py'
Slides_clean_runfile_filename = 'runfile_timeslides_clean.py'
Injection_parameters_runfile_filename = 'runfile_injection_parameter_generation.py'
Injection_detection_runfile_filename = 'runfile_injection_detection.py'
Main_search_runfile_filename = 'runfile_main_search.py'
Main_search_scramble_runfile_filename = 'runfile_main_search_scramble.py'
Short_periodicity_code_filename = 'runfile_short_periodicity_search.py'
Plotting_runfile_filename = 'runfile_plotting_results.py'
Efficiency_runfile_filename = 'runfile_efficiency_scramble_injection.py'
Efficiency_radii_runfile_filename = 'runfile_efficiency_radii_injection.py'
Pre_slides_tce_veto_code_filename = 'runfile_pre_slides_tce_veto.py'
Download_data_code_filename = 'runfile_download_target_pixels.py'
Injected_lc_creation_code_filename = 'runfile_create_injected_lcs.py'

Pre_search_job_prefix = 'pre_search_filtering'
Star_full_output_filename_postfix = 'full_output.txt'

Main_search_job_prefix = 'search'
Main_search_scramble_job_prefix = 'search_scrambled'
Short_periodicity_job_prefix = 'short_periodicity'

Slides_job_prefix = 'slides'
Slides_clean_job_prefix = 'slides_clean'
Injection_parameters_job_prefix = 'injection_parameters'
Injection_detection_job_prefix = 'injection_detection'

Plotting_job_filename_prefix = 'plotting'
Plotting_output_filename_prefix = 'output_plotting'
Plotting_error_filename_prefix = 'error_plotting'

Pre_slides_tce_veto_job_prefix = 'pre_slides_tce_veto'
Efficiency_job_prefix = 'efficiency'
Efficiency_radii_job_prefix = 'efficiency_radii'

Injected_lc_creation_job_prefix = 'injected_lc_creation'

Download_data_job_prefix = 'download_data'
