#!/usr/bin/env python3

import os
core_num = "1"
os.environ["OMP_NUM_THREADS"] = core_num
os.environ["OPENBLAS_NUM_THREADS"] = core_num
os.environ["MKL_NUM_THREADS"] = core_num
os.environ["VECLIB_MAXIMUM_THREADS"] = core_num
os.environ["NUMEXPR_NUM_THREADS"] = core_num
import numpy as np
import locations as locs
# from tce_parameters import (Neighbors_search_radius_pix, Pixel_scale, Gaia_fields)

from astropy.table import Table, Column, vstack
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from astropy.coordinates import SkyCoord
import warnings

Gaia_field_names_dict = {
    'radius': 'radius_gspphot',
    'mass': 'mass_flame',
    'teff': 'teff_gspphot',
    'metallicity': 'mh_gspphot',
    'logg': 'logg_gspphot',
    'phot_g_mean_mag': 'phot_g_mean_mag',
    'kepmag': 'kepmag_kic',
    'parallax': 'parallax',
    'bp_rp': 'bp_rp',
    'ra': 'ra',
    'dec': 'dec',
    'ruwe': 'ruwe',
    'nconfp': 'nconfp_kic',
    'non_single_star': 'non_single_star',
    'phot_variable_flag': 'phot_variable_flag'
}

Berger_field_names_dict = {
    'radius': 'Rad',
    'mass': 'Mass',
    'teff': 'Teff',
    'metallicity': '[Fe/H]',
    'logg': 'logg',
    'distance': 'Dist',
    'density': 'rho',
    'luminosity': 'Lum',
    'age': 'Age',
}

# #####################################################################################################################
# TCE FUNCTIONS
# #####################################################################################################################


def ensure_list_str(data):
    if isinstance(data, str):
        data = [data]
    elif isinstance(data, int):
        data = [str(data)]
    return [str(d) for d in data]


def write_trigger_table(trigger_table, file_path=locs.Trigger_table_file, overwrite=True,
                        trigger_table_format=locs.Trigger_table_format,
                        fill_values=None):
    """
    , fill_values=[(aio.ascii.masked, '')]
    :param trigger_table:
    :type trigger_table:
    :param file_path:
    :type file_path:
    :param overwrite:
    :type overwrite:
    :param trigger_table_format:
    :type trigger_table_format:
    :param fill_values:
    :type fill_values:
    :return: None
    :rtype: None
    """
    if fill_values is not None:
        trigger_table.write(file_path, format=trigger_table_format, overwrite=overwrite, fill_values=fill_values)
    else:
        trigger_table.write(file_path, format=trigger_table_format, overwrite=overwrite)


def read_gaia_kepler_table(gaia_kepler_file_path=locs.Gaia_kepler_file):
    """
    Getting the Gaia-Kepler cross-match info
    Path_to_pipeine + '/KeplerFiles/kepler_dr3_good.fits'
    """
    # Getting the Gaia-Kepler cross-match info
    gaia_hdu_list = fits.open(gaia_kepler_file_path, memmap=True)
    gaia_kepler_table = Table(gaia_hdu_list[1].data)
    gaia_hdu_list.close()
    return gaia_kepler_table


def read_berger_table(berger_table_file=locs.Berger_table_file):
    """
    `target_id` field is already str and padded to 9 digits
    """
    return Table.read(berger_table_file, format='ascii.ecsv')


def read_table(file_path, fill_values=None, table_format=None):
    if table_format is None:
        if os.path.splitext(file_path)[-1] == '.ecsv':
            table_format = "ascii.ecsv"
        elif os.path.splitext(file_path)[-1] == '.csv':
            table_format = "csv"
    if table_format is None:
        if fill_values is not None:
            res = Table.read(file_path, fill_values=fill_values)
        else:
            res = Table.read(file_path)
    else:
        if fill_values is not None:
            res = Table.read(file_path, format=table_format, fill_values=fill_values)
        else:
            res = Table.read(file_path, format=table_format)
    return res


def read_trigger_table(file_path=locs.Trigger_table_file, trigger_table_format=locs.Trigger_table_format,
                       fill_values=None):
    """
    Getting the Kepler ID list
    'trlist_df.csv'

    fill_values=[(aio.ascii.masked, '')]
    :param file_path:
    :type file_path:
    :param trigger_table_format:
    :type trigger_table_format:
    :param fill_values:
    :type fill_values:
    :return:
    :rtype: astropy.table.table.Table
    """
    trigger_table = read_table(file_path=file_path, fill_values=fill_values, table_format=trigger_table_format)
    # Make sure trigger_id is in the correct format:
    tid_list = np.array(trigger_table['target_id'], dtype=str)
    tid_list = [e.rjust(9, '0') for e in tid_list]
    trigger_table['target_id'] = tid_list
    return trigger_table


def get_neighbors_file_name(target_id, neighbors_folder=locs.Neighbors_folder, search_radius_pix=None):
    if search_radius_pix is None:
        from tce_parameters import Neighbors_search_radius_pix
        search_radius_pix = Neighbors_search_radius_pix
    return os.path.join(neighbors_folder, str(target_id) + '_neigh_' + str(search_radius_pix) + '_pix.ecsv')


def read_neighbor_info(target_id, neighbors_file_path=None, neighbors_file_name=None, neighbors_folder=locs.Neighbors_folder,
                       search_radius_pix=None):
    if search_radius_pix is None:
        from tce_parameters import Neighbors_search_radius_pix
        search_radius_pix = Neighbors_search_radius_pix
    if neighbors_file_path is None:
        if neighbors_file_name is None:
            neighbors_file_name = get_neighbors_file_name(target_id=target_id, neighbors_folder=neighbors_folder,
                                                          search_radius_pix=search_radius_pix)
        neighbors_file_path = os.path.join(neighbors_folder, neighbors_file_name)
    neighbors_table = Table.read(neighbors_file_path, format="ascii.ecsv")  # , fill_values=None)
    return neighbors_table


def read_gaia_trigger_table(file_path=locs.Gaia_trigger_table_file):
    return read_table(file_path)


def retrieve_line_for_target_id(target_id, table, only_if_found=False):
    tid_list = ensure_list_str(target_id)
    if 'target_id' in table.keys():
        key_target_id = 'target_id'
    else:
        key_target_id = 'kepid'
    if not only_if_found:
        inds = [np.where(np.array(table[key_target_id]).astype(int) == int(tid))[0][0] for tid in tid_list]
    else:
        inds = [np.where(np.array(table[key_target_id]).astype(int) == int(tid))[0] for tid in tid_list]
        inds = [ind[0] for ind in inds if len(ind) > 0]
    return table[inds]


def read_gaia_kepler_crossmatch_table_for_target_id(tid_list, gaia_kepler_file_path=locs.Gaia_kepler_file,
                                                    only_if_found=False):
    tid_list = ensure_list_str(tid_list)
    gaia_kepler_table = read_gaia_kepler_table(gaia_kepler_file_path=gaia_kepler_file_path)
    return retrieve_line_for_target_id(tid_list, gaia_kepler_table, only_if_found=only_if_found)


def read_gaia_table_for_target_id(tid_list, file_path=locs.Gaia_trigger_table_file):
    tid_list = ensure_list_str(tid_list)
    gaia_trigger_table = read_gaia_trigger_table(file_path=file_path)
    return retrieve_line_for_target_id(tid_list, gaia_trigger_table)


def match_koi(target_id, period, ftt, n_transits, min_overlap_fraction=0.5, match_periods=True, period_tolerance=0.1,
              koi_dict_file=locs.Koi_dict_file, ttv_dict_file=locs.Ttv_dict_file, overlap_timing_error=0.08):
    """
    Gets matching KOI of this star to the trigger that is specified by `period`, `ftt`
    min_overlap_fraction is not important because we already require period match, and the transit time wll match somehow. it can
    be small sometimes because we cut the first and the last semi-quarters
    """
    from utils import check_transit_overlap
    period = float(period)
    ftt = float(ftt)
    res_dict = None
    is_koi, koi_dict, ttv_dict = get_koi_ttv_dicts(kepler_id=target_id, koi_dict_file=koi_dict_file, ttv_dict_file=ttv_dict_file)
    if is_koi:
        transit_overlap_mask = np.zeros(n_transits).astype(bool)
        if len(koi_dict) > 0:
            res_dict = {key: [] for key in koi_dict.keys()}
            for ind in range(len(koi_dict['koi_disposition'])):
                per_str = koi_dict['koi_period'][ind]
                if per_str == '':
                    per_str = 'nan'
                    per_float = np.nan
                    ftt_float = np.nan
                else:
                    per_float = float(per_str)
                    per_str = str(np.round(per_float, 1))
                    ftt_float = float(koi_dict['koi_time0bk'][ind])

                if not match_periods or np.abs(per_float - period) < period_tolerance:
                    transit_overlap_mask = check_transit_overlap(period=period, ftt=ftt,
                                                                 period_ref=per_float, ftt_ref=ftt_float,
                                                                 n_transits=n_transits, timing_error=overlap_timing_error)
                    if np.sum(transit_overlap_mask) > min_overlap_fraction * len(transit_overlap_mask):
                        for key in res_dict.keys():
                            res_dict[key].append(koi_dict[key][ind])
    return res_dict


# def find_koi_name(target_id, period, ftt, koi_table, atol_period=0.05, atol_ftt=0.2,
#                   find_harmonics_if_not_found=False, inv_harm_min=8, harm_max=4, ftt_range=10,
#                   find_any_target_id_match_if_not_found=False, error_if_not_found=True):
#     """Finds the KOI name for a given target ID, period, and first transit time (ftt) in the KOI table.
#        The KOI table should be an astropy.table.Table object containing the columns 'target_id' (or 'kepid'),
#        'koi_period', 'koi_time0bk', and 'kepoi_name'.
#     """
#     if 'target_id' not in koi_table.keys():
#         koi_table['target_id'] = [str(e).rjust(9, '0') for e in koi_table['kepid']]
#     target_id_mask = (koi_table['target_id'] == target_id)
#     period_mask = np.isclose(koi_table['koi_period'], period, atol=atol_period)
#     ftt_harmonics = [ftt + n * period for n in range(-ftt_range, ftt_range)]
#     ftt_mask = np.any([np.isclose(koi_table['koi_time0bk'], ftt_h, atol=atol_ftt) for ftt_h in ftt_harmonics], axis=0)
#     combined_mask = target_id_mask & period_mask & ftt_mask
#     kepoi_names = koi_table['kepoi_name'][combined_mask]
#     if len(kepoi_names) == 1:
#         return kepoi_names[0]
#     elif len(kepoi_names) > 1:
#         raise ValueError(f'Multiple KOI matches found for target_id={target_id}, period={period}, ftt={ftt}!')
#     elif len(kepoi_names) == 0:
#         if find_harmonics_if_not_found or find_any_target_id_match_if_not_found:
#             if np.sum(target_id_mask) == 0:
#                 if error_if_not_found:
#                     raise ValueError(
#                         f'No KOI match found for target_id={target_id}, period={period}, ftt={ftt}, and no entry with this target_id in the KOI table!')
#                 else:
#                     return None
#             elif find_harmonics_if_not_found:
#                 harmonic_found = False
#
#                 periods_tid = koi_table['koi_period'][target_id_mask].data
#                 ftts_tid = koi_table['koi_time0bk'][target_id_mask].data
#                 kepoi_names_tid = koi_table['kepoi_name'][target_id_mask].data
#                 kepoi_dispositions_tid = koi_table['koi_disposition'][target_id_mask].data
#                 period_harmonics = [period * n for n in
#                                     np.concatenate((1. / np.arange(inv_harm_min, 1, -1), np.arange(1, harm_max + 1)))]
#                 period_mask_harmonics = np.any([np.isclose(periods_tid, per, atol=atol_period) for per in period_harmonics], axis=0)
#                 indices_close_harmonics = np.where(period_mask_harmonics)[0]
#                 if len(indices_close_harmonics) == 0:
#                     harmonic_found = False
#                 else:
#                     for ind in indices_close_harmonics:
#                         koi_period_ind = periods_tid[ind]
#                         koi_ftt_ind = ftts_tid[ind]
#
#                         ftt_harmonics = np.array([ftts_tid[ind] + n * periods_tid[ind] for n in range(-ftt_range, ftt_range)])
#                         koi_ftt_harmonics = np.array([koi_ftt_ind + n * koi_period_ind for n in range(-ftt_range, ftt_range)])
#                         close_ftt_found = np.any([np.isclose(koi_ftt_harmonics, ftt_h, atol=atol_ftt) for ftt_h in ftt_harmonics])
#                         if close_ftt_found:
#                             harmonic_found = True
#                             koi_name_ind = kepoi_names_tid[ind]
#                             koi_disposition_ind = kepoi_dispositions_tid[ind]
#                             res = (np.array([koi_name_ind]), np.array([koi_period_ind]), np.array([koi_ftt_ind]),
#                                    np.array([koi_disposition_ind]))
#                             return res
#                 if not harmonic_found and not find_any_target_id_match_if_not_found:
#                     return None
#             if find_any_target_id_match_if_not_found:
#                 target_id_mask = koi_table['target_id'] == target_id
#                 combined_mask = target_id_mask
#                 kepoi_names = koi_table['kepoi_name'][combined_mask].data
#                 kepoi_periods = koi_table['koi_period'][combined_mask].data
#                 kepoi_ftts = koi_table['koi_time0bk'][combined_mask].data
#                 kepoi_dispositions = koi_table['koi_disposition'][combined_mask].data
#                 if len(kepoi_names) > 0:
#                     return kepoi_names, kepoi_periods, kepoi_ftts, kepoi_dispositions
#             else:
#                 if error_if_not_found:
#                     if find_any_target_id_match_if_not_found:
#                         raise ValueError(
#                             f'No KOI match found for target_id={target_id}, period={period},'
#                             + f' ftt={ftt}, even after checking any target_id match!')
#                     elif find_harmonics_if_not_found:
#                         raise ValueError(
#                             f'No KOI match found for target_id={target_id}, period={period}, ftt={ftt}, even after checking harmonics!')
#                     else:
#                         raise ValueError(
#                             f'No KOI match found for target_id={target_id}, period={period}, ftt={ftt}!')
#                 else:
#                     return None
#         else:
#             if error_if_not_found:
#                 if find_any_target_id_match_if_not_found:
#                     raise ValueError(
#                         f'No KOI match found for target_id={target_id}, period={period},'
#                         + f' ftt={ftt}, even after checking any target_id match!')
#                 elif find_harmonics_if_not_found:
#                     raise ValueError(
#                         f'No KOI match found for target_id={target_id}, period={period}, ftt={ftt}, even after checking harmonics!')
#                 else:
#                     raise ValueError(
#                         f'No KOI match found for target_id={target_id}, period={period}, ftt={ftt}!')
#             else:
#                 return None


def _largest_coherent_overlap(trigger_cycles, koi_cycles):
    """Find the largest set of overlaps with one consistent cycle ratio.

    :param numpy.ndarray trigger_cycles: Increasing trigger cycle numbers.
    :param numpy.ndarray koi_cycles: Matched KOI cycle numbers in the same order.
    :return: The largest number of overlaps sharing a cycle ratio and whether
        that ratio is 1:1. A 1:1 pattern wins a tie.
    :rtype: tuple[int, bool]
    """
    count = trigger_cycles.size
    if count == 0:
        return 0, False

    # A constant difference between cycle numbers identifies a 1:1 pattern.
    _, counts = np.unique(koi_cycles - trigger_cycles, return_counts=True)
    best = int(counts.max())
    one_to_one = True

    # Use each overlap as an anchor and compare the reduced cycle steps
    # to later overlaps. Steps (3, 7) and (6, 14) share the same ratio.
    for i in range(count - best):
        if count - i <= best:
            break

        trigger_steps = trigger_cycles[i + 1:] - trigger_cycles[i]
        koi_steps = koi_cycles[i + 1:] - koi_cycles[i]
        divisor = np.gcd(trigger_steps, koi_steps)
        steps = np.column_stack((trigger_steps // divisor, koi_steps // divisor))
        _, counts = np.unique(steps, axis=0, return_counts=True)
        support = int(counts.max()) + 1  # Include the anchor itself.

        if support > best:
            best = support
            one_to_one = False

    return best, one_to_one


def koi_overlap_details(target_id, period, ftt, koi_table, *,
                        get_exact_observed_windows=False,
                        data_location=None,
                        quarter_times_first=0,
                        atol_ftt=0.2,
                        rtol_ftt=0.02,
                        use_koi_duration=False,
                        scale_koi_duration_by=1.0 / 24,
                        trigger_duration=None,
                        duration_fraction=0.5,
                        tolerance_rule="half_sum"):
    """Transit-by-transit coincidence of a trigger with every KOI row of its target (the numbers find_koi_name uses).

    The trigger transits are predicted in the observed windows (Q1-Q16 quarters identified from the file names if
    get_exact_observed_windows, else continuous Q1-Q16 coverage); "predicted" means that some of them can fall in data
    gaps. For every trigger transit the nearest transit of the KOI linear ephemeris is found; the trigger transit
    coincides with the KOI if the two centres are closer than the timing tolerance of this KOI. CHANGED 2026-12-08
    (user): the tolerance is (KOI duration + trigger duration) / 2, i.e. the two transits overlap (tolerance_rule
    "half_sum"); the previous rule duration_fraction * max(KOI duration, trigger duration) is tolerance_rule "half_max".
    If only one of the durations is known, duration_fraction * that duration; if none, max(atol_ftt, rtol_ftt * shorter
    period).

    :param target_id: Padded or unpadded Kepler target ID.
    :type target_id: str or int
    :param float period: Trigger period in days.
    :param float ftt: Trigger reference epoch in BKJD.
    :param astropy.table.Table koi_table: Catalog with target_id or kepid, koi_period, koi_time0bk (and koi_duration if
        use_koi_duration). Rows of other targets are ignored.
    :param bool get_exact_observed_windows: see find_koi_name.
    :param data_location: see find_koi_name.
    :param int quarter_times_first: see find_koi_name.
    :param float atol_ftt: see find_koi_name.
    :param float rtol_ftt: see find_koi_name.
    :param bool use_koi_duration: see find_koi_name.
    :param float scale_koi_duration_by: see find_koi_name.
    :param trigger_duration: Trigger duration in days, or None.
    :param float duration_fraction: see find_koi_name.
    :param str tolerance_rule: NEW 2026-12-08. "half_sum" (default): (KOI duration + trigger duration) / 2 when both
        are known; "half_max": duration_fraction * max of the two (the rule before 2026-12-08).
    :return: dict with
        rows: the same-target catalog rows (astropy Table), in this order everywhere below;
        valid: bool array, True for rows with a positive finite period and a finite epoch;
        tolerances: timing tolerance per row, days;
        total: number of predicted trigger transits in the observed windows (None if no valid row: then the windows
            are not looked up, as in find_koi_name);
        trigger_cycles: cycle numbers of these trigger transits (None if no valid row);
        trigger_times: their predicted mid-times, BKJD (None if no valid row);
        window_starts, window_ends: the observed windows used, BKJD (only if a valid row exists; NEW 2026-12-07);
        objects: list (one per row, None for invalid rows) of dicts with
            step: round(trigger period / KOI period),
            full_alignment: the first and last predicted trigger transits both coincide at this step (step >= 1),
            close_cycles, close_koi_cycles, close_offsets: trigger cycles that coincide with a KOI transit, the KOI cycle
                numbers, and the signed offsets trigger - KOI (days),
            n_close: number of coinciding trigger transits,
            support_close, one_to_one_close: largest group of coinciding transits with one consistent cycle ratio, and
                whether that ratio is 1:1 (the long-period MES fallback uses these),
            support, one_to_one: the same for ordinary matching (total and step == 1 if full_alignment, else the
                *_close values),
            rms, rms_close: RMS timing offset (days) of the coherent group of (support, one_to_one) and of
                (support_close, one_to_one_close); nan if the group is empty.
    :rtype: dict
    :raises ValueError: If parameters are invalid.
    :raises FileNotFoundError: If filename-based coverage is enabled and the target folder or its Q1–Q16 long-cadence
        files are missing (only looked up if the target has a valid row).
    """
    from tce_parameters import get_target_observing_windows_start_end_times
    from tce_parameters import Quarter_1_start, Quarter_16_end

    get_exact_observed_windows = get_exact_observed_windows and data_location is not None

    period, ftt = float(period), float(ftt)
    if not np.isfinite(period) or period <= 0 or not np.isfinite(ftt):
        raise ValueError("Require a positive finite period and a finite epoch")

    settings = np.array([atol_ftt, rtol_ftt, duration_fraction])
    if np.any(~np.isfinite(settings) | (settings < 0)):
        raise ValueError("Timing tolerance parameters must be finite and nonnegative")

    if trigger_duration is not None and (not np.isfinite(trigger_duration) or trigger_duration <= 0):
        raise ValueError("trigger_duration must be positive and finite")

    id_column = "target_id" if "target_id" in koi_table.keys() else "kepid"
    ids = koi_table[id_column]
    padded_ids = np.char.zfill(np.asarray(ids).astype(str), 9)
    target_mask = padded_ids == str(target_id).zfill(9)
    rows = koi_table[target_mask & ~np.ma.getmaskarray(ids)]

    koi_periods = np.ma.asarray(rows["koi_period"], dtype=float).filled(np.nan)
    koi_epochs = np.ma.asarray(rows["koi_time0bk"], dtype=float).filled(np.nan)
    valid = np.isfinite(koi_periods) & (koi_periods > 0) & np.isfinite(koi_epochs)

    durations = np.nan
    if use_koi_duration:
        if not np.isfinite(scale_koi_duration_by) or scale_koi_duration_by <= 0:
            raise ValueError("scale_koi_duration_by must be positive and finite")

        duration_values = np.ma.asarray(rows["koi_duration"], dtype=float).filled(np.nan)
        with np.errstate(over="ignore", under="ignore"):
            duration_days = duration_values * scale_koi_duration_by

        valid_durations = np.isfinite(duration_days) & (duration_days > 0)
        durations = np.where(valid_durations, duration_days, np.nan)

    if tolerance_rule not in ("half_sum", "half_max"):
        raise ValueError("tolerance_rule must be 'half_sum' or 'half_max'")
    trigger_duration_days = np.nan if trigger_duration is None else trigger_duration
    longest = np.fmax(durations, trigger_duration_days)

    # Both matching rules use the same uncapped timing tolerance.
    shorter_periods = np.minimum(period, koi_periods)
    fallback = np.maximum(atol_ftt, rtol_ftt * shorter_periods)
    duration_tolerance = duration_fraction * longest
    if tolerance_rule == "half_sum":  # CHANGED 2026-12-08: the two transits overlap
        both_known = np.isfinite(durations) & np.isfinite(trigger_duration_days)
        duration_tolerance = np.where(both_known, 0.5 * (durations + trigger_duration_days), duration_tolerance)
    tolerances = np.where(np.isnan(longest), fallback, duration_tolerance) * np.ones(len(rows))

    res = {"rows": rows, "valid": valid, "tolerances": tolerances, "total": None, "trigger_cycles": None,
           "trigger_times": None, "objects": [None] * len(rows)}
    if not np.any(valid):
        return res

    if get_exact_observed_windows:
        starts, ends = get_target_observing_windows_start_end_times(
            target_id, location=data_location, quarter_times_first=quarter_times_first)
    else:
        starts = np.array([Quarter_1_start])
        ends = np.array([Quarter_16_end])

    # Keep the original cycle numbers across observing gaps.
    first = np.ceil((starts - ftt) / period).astype(np.int64)
    last = np.floor((ends - ftt) / period).astype(np.int64)
    keep = first <= last
    first, last = first[keep], last[keep]
    total = int(np.sum(last - first + 1))
    trigger_cycles = (np.concatenate([np.arange(lo, hi + 1) for lo, hi in zip(first, last)]) if total > 0
                      else np.zeros(0, dtype=np.int64))
    res.update(total=total, trigger_cycles=trigger_cycles, trigger_times=ftt + trigger_cycles * period,
               window_starts=np.asarray(starts, dtype=float), window_ends=np.asarray(ends, dtype=float))  # CHANGED 2026-12-07: windows returned

    def get_overlaps(index, *, include_all=False):
        # nearest KOI transit to each covered trigger transit; by default only the coinciding ones
        koi_period = koi_periods[index]
        deltas = ftt - koi_epochs[index] + trigger_cycles * period
        koi_cycles = np.rint(deltas / koi_period).astype(np.int64)
        offsets = deltas - koi_cycles * koi_period
        if include_all:
            return trigger_cycles, koi_cycles, offsets
        close = np.abs(offsets) <= tolerances[index]
        return trigger_cycles[close], koi_cycles[close], offsets[close]

    def coherent_rms(index, support, one_to_one):
        # smallest RMS among coherent groups of the given size
        cycles, koi_cycles, offsets = get_overlaps(index, include_all=(support == total))
        if offsets.size == support:
            return float(np.sqrt(np.mean(offsets**2)))

        squared = offsets**2
        if one_to_one:
            # A constant cycle-number difference identifies a 1:1 group.
            _, groups, counts = np.unique(koi_cycles - cycles, return_inverse=True, return_counts=True)
            sums = np.bincount(groups, weights=squared)
            return float(np.sqrt(np.min(sums[counts == support]) / support))

        # Group harmonic overlaps by cycle ratio relative to each anchor.
        best_sum = np.inf
        for anchor in range(cycles.size - support + 1):
            trigger_steps = cycles[anchor + 1:] - cycles[anchor]
            koi_steps = koi_cycles[anchor + 1:] - koi_cycles[anchor]
            divisor = np.gcd(trigger_steps, koi_steps)
            steps = np.column_stack((trigger_steps // divisor, koi_steps // divisor))
            _, groups, counts = np.unique(steps, axis=0, return_inverse=True, return_counts=True)

            supporting = counts == support - 1
            if np.any(supporting):
                sums = np.bincount(groups, weights=squared[anchor + 1:])
                best_sum = min(best_sum, squared[anchor] + np.min(sums[supporting]))

        return float(np.sqrt(best_sum / support))

    for i in np.flatnonzero(valid):
        koi_period, koi_epoch = koi_periods[i], koi_epochs[i]
        step = round(period / koi_period)
        full_alignment = False
        if total > 0:
            delta = ftt - koi_epoch + first[0] * period
            first_offset = delta - koi_period * np.rint(delta / koi_period)
            drift = period - step * koi_period
            last_offset = first_offset + (last[-1] - first[0]) * drift
            # Passing endpoints establish full alignment at this step.
            full_alignment = bool(step >= 1 and max(abs(first_offset), abs(last_offset)) <= tolerances[i])
        cycles, koi_cycles, offsets = get_overlaps(i)
        support_close, one_to_one_close = _largest_coherent_overlap(cycles, koi_cycles)
        support, one_to_one = (total, step == 1) if full_alignment else (support_close, one_to_one_close)
        res["objects"][i] = {
            "step": step, "full_alignment": full_alignment,
            "close_cycles": cycles, "close_koi_cycles": koi_cycles, "close_offsets": offsets, "n_close": int(cycles.size),
            "support_close": int(support_close), "one_to_one_close": bool(one_to_one_close),
            "support": int(support), "one_to_one": bool(one_to_one),
            "rms": coherent_rms(i, support, one_to_one) if support > 0 else np.nan,
            "rms_close": coherent_rms(i, support_close, one_to_one_close) if support_close > 0 else np.nan}
    return res


def period_relation(trigger_period, trigger_ftt, object_period, object_epoch, tolerance, t_min, t_max, kmax=50):
    """NEW 2026-12-07 (moved here from harmonic_relation of runfile_koi_tce_coincidence_removal_check.py; the tolerance is
    now passed directly, the same tolerance as the coincidences). Whether the trigger period is an integer multiple of the
    object period (P_trig = k P) or the object period an integer multiple of the trigger period (P = k P_trig), k = 1..kmax,
    coherently over [t_min, t_max], at the same phase or at any other phase.

    The transits of the longer-period one (trigger for P_trig = k P, object for P = k P_trig) in [t_min, t_max] are folded
    on the shorter period around the transit of the other one. The offsets (days, unwrapped) must have a spread
    max - min <= 2 x tolerance: they stay at one phase of the shorter period. same_phase: all |offsets| <= tolerance (the
    transits coincide; for P = k P_trig every object transit is on a trigger transit). The smallest k is returned (for
    P_trig = k P first).

    :param float trigger_period: days.
    :param float trigger_ftt: a trigger mid-time, BKJD.
    :param float object_period: days.
    :param float object_epoch: an object mid-time, BKJD.
    :param float tolerance: coincidence tolerance, days.
    :param float t_min: start of the data, BKJD.
    :param float t_max: end of the data, BKJD.
    :param int kmax: largest k tried.
    :return: None if no relation, else dict with relation ('P_trig = k P' or 'P = k P_trig'), k, period_ratio
        (P_trig / P), offset_days (median offset, in [-P_short/2, P_short/2)), offset_spread_hours, tolerance_hours, phase
        (median offset / shorter period, in [-0.5, 0.5)), same_phase, n_transits (transits of the longer-period one in the data)
    :rtype: dict or None
    """
    if not (np.isfinite(object_period) and object_period > 0 and np.isfinite(object_epoch)):
        return None
    for k in range(1, int(kmax) + 1):
        for relation, p_long, p_short, t_long, t_short in [("P_trig = k P", trigger_period, object_period, trigger_ftt, object_epoch),
                                                           ("P = k P_trig", object_period, trigger_period, object_epoch, trigger_ftt)]:
            if k == 1 and relation == "P = k P_trig":
                continue
            # quick rejection: the accumulated mismatch over the data cannot exceed the allowed spread
            if abs(p_long - k * p_short) * (t_max - t_min) / p_long > 2 * tolerance + 1e-12:
                continue
            n = np.arange(np.ceil((t_min - t_long) / p_long), np.floor((t_max - t_long) / p_long) + 1)
            if len(n) == 0:
                continue
            offsets = (t_long + n * p_long - t_short + p_short / 2) % p_short - p_short / 2
            offsets = np.unwrap(offsets / p_short * 2 * np.pi) * p_short / (2 * np.pi)
            spread = float(np.max(offsets) - np.min(offsets))
            if spread > 2 * tolerance:
                continue
            median = float((np.median(offsets) + p_short / 2) % p_short - p_short / 2)
            offsets = (offsets + p_short / 2) % p_short - p_short / 2
            return {"relation": relation, "k": k, "period_ratio": float(trigger_period / object_period), "offset_days": median,
                    "offset_spread_hours": spread * 24, "tolerance_hours": float(tolerance * 24), "phase": median / p_short,
                    "same_phase": bool(np.all(np.abs(offsets) <= tolerance)), "n_transits": int(len(n))}
    return None


Coincidence_categories = ("exact_coincidence", "harmonics", "coincident_transits", "same_or_harmonic_period_different_phase")


def find_koi_name(target_id, period, ftt, koi_table, *,
                  find_harmonics_if_not_found=False,
                  find_any_target_id_match_if_not_found=False,
                  error_if_not_found=True,
                  get_exact_observed_windows=False,
                  data_location=None,
                  quarter_times_first=0,
                  atol_ftt=0.2,
                  rtol_ftt=0.02,
                  max_phase_offset=0.10,
                  use_koi_duration=False,
                  scale_koi_duration_by=1.0 / 24,
                  trigger_duration=None,
                  duration_fraction=0.5,
                  min_transits=3,
                  sparse_min_transits=2,
                  sparse_max_transits=5,
                  min_overlap_fraction=0.0,
                  p_max_search=None,
                  mes_search=None,
                  use_koi_dispositions_for_ranking=True,
                  rms_tie_threshold=1e-4,
                  period_relation_kmax=50,
                  tolerance_rule="half_sum"):
    """Match a trigger to a KOI by transit overlap, with an optional MES fallback, and classify EVERY KOI of the target:
    exact coincidence, harmonic, coincident transits only, or same/harmonic period at another phase. CHANGED 2026-12-07:
    returns a dict of dicts (below); the matching rules and the ranking are unchanged, except the timing tolerance
    (CHANGED 2026-12-08: (KOI duration + trigger duration) / 2, see koi_overlap_details). The chance probabilities are NOT
    computed here (CHANGED 2026-12-08): see chance_coincidence_probabilities, which needs the data coverage and all the
    objects of the star.

    Matching (unchanged): try ordinary coherent-overlap matching first. If no ordinary match qualifies, a KOI above
    p_max_search can qualify with at least one overlap and a catalog MES greater than mes_search. Prefer the highest
    catalog MES among qualifying fallback matches. Rank ordinary matches and exact fallback MES ties by overlap count, RMS
    timing offset (RMS values within rms_tie_threshold of the smallest count as tied), and disposition (if
    use_koi_dispositions_for_ranking), in that order. If several remain, return the one with the smallest RMS; a warning
    is issued whenever several KOIs tie on overlap count. The transit-by-transit numbers come from koi_overlap_details.

    Category of every KOI row with a usable ephemeris (exclusive, first that applies):
    - exact_coincidence: qualifies for ordinary matching with a 1:1 cycle ratio;
    - harmonics: qualifies for ordinary matching with another cycle ratio (whether or not find_harmonics_if_not_found
      allows it to be THE match), or qualifies for the long-period MES fallback (match_rule 'mes_fallback');
    - same_or_harmonic_period_different_phase: period_relation finds P_trig = k P or P = k P_trig (k <= period_relation_kmax)
      with the transits at another phase (not coinciding);
    - coincident_transits: at least one coincident trigger transit, but none of the above (too few, or not coherent);
    - none: no coincident trigger transit and no period relation.
    A period relation at the SAME phase is reported in period_relation of the entry, whatever its category.

    :param target_id: Padded or unpadded Kepler target ID.
    :type target_id: str or int
    :param float period: Trigger period in days.
    :param float ftt: Trigger reference epoch in BKJD.
    :param astropy.table.Table koi_table: Catalog containing target_id or kepid, koi_period, koi_time0bk, kepoi_name, and
        koi_disposition. Include koi_duration to use catalog durations and koi_max_mult_ev for the long-period MES fallback.
    :param bool find_harmonics_if_not_found: Include coherent non-1:1 matches in ordinary matching (for THE match; the
        harmonics category is filled anyway). The MES fallback is independent of this flag.
    :param bool find_any_target_id_match_if_not_found: legacy: the target rows used to be returned when nothing matched;
        all the rows are now always in all_objects. If True, a miss does not raise even if error_if_not_found.
    :param bool error_if_not_found: Raise ValueError if there is no match. Several winners with exactly equal smallest
        RMS raise regardless of this setting.
    :param bool get_exact_observed_windows: Use nominal BKJD bounds for the available Q1-Q16 quarters identified from
        filenames. If False or data_location is None, use continuous Q1-Q16 coverage.
    :param data_location: Data root, prefix folder, or target folder. None disables filename-based coverage.
    :param int quarter_times_first: First quarter in the quarter-time files. Use 0 for Q0 or 1 for Q1.
    :param float atol_ftt: Absolute timing allowance in days when no duration is available.
    :param float rtol_ftt: Relative timing allowance when no duration is available, as a fraction of the shorter period.
    :param float max_phase_offset: Legacy argument retained for callers. This version uses the uncapped timing tolerance.
    :param bool use_koi_duration: Read each KOI's duration from the koi_duration column.
    :param float scale_koi_duration_by: Multiplier converting catalog durations to days. The default converts hours to days.
    :param trigger_duration: Trigger duration in days, or None.
    :param float duration_fraction: Fraction of the larger available duration to use as the timing allowance.
    :param int min_transits: Minimum coherent overlap count for triggers with more than sparse_max_transits covered transits.
    :param int sparse_min_transits: Minimum coherent overlap count for triggers with at most sparse_max_transits covered transits.
    :param int sparse_max_transits: Largest covered trigger count eligible for the sparse minimum.
    :param float min_overlap_fraction: Minimum fraction of covered trigger transits in an ordinary coherent match.
    :param float p_max_search: Upper search period in days. Only KOIs strictly above this value qualify for the MES fallback.
    :param mes_search: Trigger detection statistic. None disables the fallback.
    :param bool use_koi_dispositions_for_ranking: Break ties on overlap count and RMS by koi_disposition.
    :param float rms_tie_threshold: Absolute threshold in days for RMS ties.
    :param int period_relation_kmax: NEW. Largest k of the period relations (P_trig = k P, P = k P_trig).
    :param str tolerance_rule: NEW 2026-12-08, see koi_overlap_details ("half_sum" default, "half_max" the old rule).
    :return: dict with
        match: the entry of THE match (the object the old version returned), or None. match['is_direct'] True = the old
            str return (1:1 ordinary match), False = the old tuple return (harmonic or MES-fallback match);
        exact_coincidence, harmonics, coincident_transits, same_or_harmonic_period_different_phase: the entry of the best
            object of this category, or None (the match if it is in the category; else exact/harmonics: most coherent
            coincidences, then smallest RMS; coincident_transits: most coincidences, then smallest RMS;
            different phase: smallest k, then the phase closest to 0.5);
        all_objects: dict kepoi_name -> entry, for every catalog row of the target (also rows without a usable ephemeris);
        n_trigger_transits: number of predicted trigger transits in the observed windows (None if no usable row);
        required_coincidences: coherent coincidences required for ordinary matching (None if no usable row);
        tie_warning: the text of the tie warning, or None.
        Every entry (dict): kepoi_name, koi_period, koi_time0bk, koi_disposition, koi_duration_hours, koi_max_mult_ev,
        valid_ephemeris, category, is_selected_match, is_direct (selected match only, else None), match_rule ('ordinary',
        'mes_fallback' or None), coincidence_out_of_transits (n_coincident, n_trigger_transits), n_coincident,
        n_trigger_transits, coherent_support, coherent_one_to_one, step, full_alignment, rms (days), rms_hours,
        tolerance_hours, coincident_trigger_cycles, coincident_offsets_hours, period_ratio (P_trig / P), period_relation
        (dict of period_relation or None).
    :rtype: dict
    :raises ValueError: If parameters are invalid, a required match is missing, or several winners have exactly equal
        smallest RMS.
    :raises KeyError: If an enabled check requires a missing catalog column.
    :raises FileNotFoundError: If filename-based coverage is enabled and the target folder or its Q1-Q16 long-cadence
        files are missing.
    """
    if p_max_search is None:
        from pipeline_parameters import P_max_search
        p_max_search = P_max_search

    count_thresholds = (min_transits, sparse_min_transits, sparse_max_transits)
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in count_thresholds):
        raise ValueError("Transit count thresholds must be integers")

    valid_minimums = 2 <= sparse_min_transits <= min_transits
    if not valid_minimums or sparse_max_transits < sparse_min_transits:
        raise ValueError("Require 2 <= sparse_min_transits <= min_transits "
                         "and sparse_max_transits >= sparse_min_transits")

    if not 0 <= min_overlap_fraction <= 1 or not 0 < max_phase_offset < 0.5:
        raise ValueError("Require 0 <= min_overlap_fraction <= 1 "
                         "and 0 < max_phase_offset < 0.5")

    if mes_search is not None:
        mes_search = float(mes_search)
        p_max_search = float(p_max_search)
        if not np.isfinite(mes_search):
            raise ValueError("mes_search must be finite or None")
        if not np.isfinite(p_max_search) or p_max_search <= 0:
            raise ValueError("p_max_search must be positive and finite")

    details = koi_overlap_details(target_id, period, ftt, koi_table, get_exact_observed_windows=get_exact_observed_windows,
                                  data_location=data_location, quarter_times_first=quarter_times_first, atol_ftt=atol_ftt,
                                  rtol_ftt=rtol_ftt, use_koi_duration=use_koi_duration,
                                  scale_koi_duration_by=scale_koi_duration_by, trigger_duration=trigger_duration,
                                  duration_fraction=duration_fraction, tolerance_rule=tolerance_rule)
    rows, valid, total, objects = details["rows"], details["valid"], details["total"], details["objects"]
    tolerances = details["tolerances"]
    koi_periods = np.ma.asarray(rows["koi_period"], dtype=float).filled(np.nan)
    koi_epochs = np.ma.asarray(rows["koi_time0bk"], dtype=float).filled(np.nan)
    has_mes_column = "koi_max_mult_ev" in rows.colnames
    koi_mes = (np.ma.asarray(rows["koi_max_mult_ev"], dtype=float).filled(np.nan) if has_mes_column
               else np.full(len(rows), np.nan))

    candidates = {}  # row index -> (support, one_to_one, rms)
    used_mes_fallback = False
    required = None
    qualifies_ordinary = np.zeros(len(rows), dtype=bool)  # NEW: for the categories, whatever find_harmonics_if_not_found
    qualifies_mes = np.zeros(len(rows), dtype=bool)  # NEW: for the categories, whether or not the fallback is used

    if np.any(valid):
        required = sparse_min_transits if total <= sparse_max_transits else min_transits
        required = max(required, int(np.ceil(min_overlap_fraction * total)))

        for i in np.flatnonzero(valid):
            qualifies_ordinary[i] = total >= required and objects[i]["support"] >= required
        if mes_search is not None and total > 0:
            for i in np.flatnonzero(valid & (koi_periods > p_max_search)):
                qualifies_mes[i] = has_mes_column and np.isfinite(koi_mes[i]) and koi_mes[i] > mes_search and objects[i]["n_close"] > 0

        # Try ordinary direct and harmonic matching first.
        for i in np.flatnonzero(qualifies_ordinary):
            obj = objects[i]
            # full alignment gives support = total; otherwise the largest coherent group of coinciding transits
            if obj["one_to_one"] or find_harmonics_if_not_found:
                candidates[i] = (obj["support"], obj["one_to_one"], obj["rms"])

        # Only a miss in ordinary matching opens the long-period fallback.
        # One overlap can qualify here, even below the ordinary minimum.
        if not candidates and mes_search is not None and total > 0 and not has_mes_column \
                and np.any(valid & (koi_periods > p_max_search)):
            raise KeyError("koi_max_mult_ev")  # as before: the fallback needs the catalog MES
        if not candidates and np.any(qualifies_mes):
            for i in np.flatnonzero(qualifies_mes):
                obj = objects[i]
                candidates[i] = (obj["support_close"], obj["one_to_one_close"], obj["rms_close"])
            used_mes_fallback = True
            best_mes = max(koi_mes[i] for i in candidates)
            candidates = {i: match for i, match in candidates.items()
                          if koi_mes[i] == best_mes}

    context = f"target_id={target_id}, period={period}, ftt={ftt}"
    selected_index = None
    tie_warning = None
    if candidates:
        best_support = max(support for support, _, _ in candidates.values())
        winners = [i for i, (support, _, _) in candidates.items()
                   if support == best_support]

        if len(winners) > 1:
            # Compare timing only among KOIs tied for the highest count.
            tied = winners
            rms = {i: candidates[i][2] for i in tied}
            best_rms = min(rms.values())
            winners = [i for i in tied if rms[i] - best_rms <= rms_tie_threshold]

            dispositions = {i: str(rows["koi_disposition"][i]).strip().upper()
                            for i in tied}

            if len(winners) > 1 and use_koi_dispositions_for_ranking:
                disposition_priority = {"CONFIRMED": 2, "CANDIDATE": 1, "FALSE POSITIVE": 0}
                priorities = {i: disposition_priority.get(dispositions[i], -1)
                              for i in winners}
                best_priority = max(priorities.values())
                winners = [i for i in winners if priorities[i] == best_priority]

            details_text = ", ".join(f"{rows['kepoi_name'][i]} "
                                     f"({dispositions[i]}, period={koi_periods[i]:.12g} d, "
                                     f"strength={best_support}/{total} coherent overlaps, "
                                     f"RMS offset={rms[i] * 1440:.6g} min)"
                                     for i in tied)

            # still several: keep the smallest RMS; an exactly equal smallest RMS cannot be decided
            if len(winners) > 1:
                best_winner_rms = min(rms[i] for i in winners)
                winners = [i for i in winners if rms[i] == best_winner_rms]
                if len(winners) > 1:
                    raise ValueError(f"Multiple KOI matches remain tied with exactly equal RMS for {context}: {details_text}")

            tie_warning = (f"KOI matches tied on overlap count for {context}: {details_text}. "
                           f"Selected {rows['kepoi_name'][winners[0]]}.")
            warnings.warn(tie_warning, UserWarning, stacklevel=2)

        selected_index = winners[0]
    elif error_if_not_found and not (len(rows) and find_any_target_id_match_if_not_found):
        raise ValueError(f"No KOI match found for {context}")

    # NEW 2026-12-07: one entry per catalog row, with its category
    have_windows = total is not None
    t_min = float(details["window_starts"][0]) if have_windows else np.nan
    t_max = float(details["window_ends"][-1]) if have_windows else np.nan
    if use_koi_duration and "koi_duration" in rows.colnames:
        durations_hours = np.ma.asarray(rows["koi_duration"], dtype=float).filled(np.nan) * scale_koi_duration_by * 24
    else:
        durations_hours = np.full(len(rows), np.nan)

    all_objects = {}
    for i in range(len(rows)):
        name = str(rows["kepoi_name"][i])
        entry = {"kepoi_name": name, "koi_period": float(koi_periods[i]), "koi_time0bk": float(koi_epochs[i]),
                 "koi_disposition": str(rows["koi_disposition"][i]) if "koi_disposition" in rows.colnames else "",
                 "koi_duration_hours": float(durations_hours[i]), "koi_max_mult_ev": float(koi_mes[i]),
                 "valid_ephemeris": bool(valid[i]), "category": "none", "is_selected_match": i == selected_index,
                 "is_direct": None, "match_rule": None, "coincidence_out_of_transits": (0, total), "n_coincident": 0,
                 "n_trigger_transits": total, "coherent_support": 0, "coherent_one_to_one": None, "step": None,
                 "full_alignment": None, "rms": np.nan, "rms_hours": np.nan, "tolerance_hours": float(tolerances[i] * 24),
                 "coincident_trigger_cycles": [], "coincident_offsets_hours": [],
                 "period_ratio": float(period / koi_periods[i]) if valid[i] else np.nan, "period_relation": None}
        obj = objects[i]
        if valid[i] and obj is not None:
            entry.update(coincidence_out_of_transits=(obj["n_close"], total), n_coincident=obj["n_close"],
                         coherent_support=obj["support"], coherent_one_to_one=obj["one_to_one"], step=int(obj["step"]),
                         full_alignment=obj["full_alignment"], rms=float(obj["rms"]), rms_hours=float(obj["rms"] * 24),
                         coincident_trigger_cycles=[int(c) for c in obj["close_cycles"]],
                         coincident_offsets_hours=[float(o * 24) for o in obj["close_offsets"]])
            relation = period_relation(period, ftt, koi_periods[i], koi_epochs[i], tolerances[i], t_min, t_max, period_relation_kmax)
            entry["period_relation"] = relation
            if qualifies_ordinary[i]:
                entry.update(category="exact_coincidence" if obj["one_to_one"] else "harmonics", match_rule="ordinary")
            elif qualifies_mes[i]:
                entry.update(category="harmonics", match_rule="mes_fallback")
            elif relation is not None and not relation["same_phase"]:
                entry["category"] = "same_or_harmonic_period_different_phase"
            elif obj["n_close"] > 0:
                entry["category"] = "coincident_transits"
        if i == selected_index:
            entry["is_direct"] = bool(candidates[i][1] and not used_mes_fallback)
            entry["match_rule"] = "mes_fallback" if used_mes_fallback else "ordinary"
        while name in all_objects:  # never overwrite a row with the same name
            name += "_dup"
        all_objects[name] = entry

    def nan_last(value):
        return value if value is not None and np.isfinite(value) else np.inf

    sort_keys = {"exact_coincidence": lambda e: (-e["coherent_support"], nan_last(e["rms"])),
                 "harmonics": lambda e: (-e["coherent_support"], nan_last(e["rms"])),
                 "coincident_transits": lambda e: (-e["n_coincident"], nan_last(e["rms"])),
                 "same_or_harmonic_period_different_phase": lambda e: (e["period_relation"]["k"],
                                                                       abs(abs(e["period_relation"]["phase"]) - 0.5))}
    match = next((e for e in all_objects.values() if e["is_selected_match"]), None)
    res = {"match": match}
    for category in Coincidence_categories:
        in_category = [e for e in all_objects.values() if e["category"] == category]
        if match is not None and match["category"] == category:
            res[category] = match
        else:
            res[category] = min(in_category, key=sort_keys[category]) if in_category else None
    res.update(all_objects=all_objects, n_trigger_transits=total, required_coincidences=required, tie_warning=tie_warning)
    return res


def tce_rows_as_koi_table(tce_rows):
    """Rename the columns of DR25 TCE rows to the KOI column names that find_koi_name reads.

    :param tce_rows: astropy Table with rows of tce_table (columns target_id, tce_plnt_num, tce_period, tce_time0bk,
        tce_duration [hours], tce_max_mult_ev, linked_koi_disposition).
    :returns: astropy Table with columns target_id, kepoi_name (= tce_plnt_num), koi_period, koi_time0bk,
        koi_duration, koi_max_mult_ev, koi_disposition (disposition of the linked KOI, 'NOT KOI' if none).
    """
    return Table({'target_id': tce_rows['target_id'], 'kepoi_name': tce_rows['tce_plnt_num'],
                  'koi_period': tce_rows['tce_period'], 'koi_time0bk': tce_rows['tce_time0bk'],
                  'koi_duration': tce_rows['tce_duration'], 'koi_max_mult_ev': tce_rows['tce_max_mult_ev'],
                  'koi_disposition': tce_rows['linked_koi_disposition']})


def find_tce_match(target_id, period, ftt, tce_table, *, find_harmonics_if_not_found=True, error_if_not_found=False,
                   use_tce_duration=True, **find_koi_name_kwargs):
    """Match a trigger to a DR25 TCE of the same star, with exactly the matching rules of find_koi_name, and classify every
    TCE of the star (find_koi_name categories). CHANGED 2026-12-07: returns the dict of dicts of
    find_koi_name (it used to return a tuple or None).

    The star's TCE rows are renamed to KOI columns (tce_rows_as_koi_table) and passed to find_koi_name, so overlap
    counting, harmonics and the long-period MES fallback (tce_max_mult_ev instead of koi_max_mult_ev) are identical.
    The ranking does not use KOI information (use_koi_dispositions_for_ranking=False): TCEs tied on overlap count are
    ranked by RMS timing offset only, and the smallest RMS is returned with a warning (rms_tie_threshold, passed in
    find_koi_name_kwargs, sets which RMS values count as tied). Several TCEs with exactly equal smallest RMS raise.

    :param target_id: padded or unpadded Kepler target id.
    :param period: trigger period [days].
    :param ftt: trigger first transit time [BKJD].
    :param tce_table: DR25 TCE table with the columns of tce_rows_as_koi_table, and optionally tce_nkoi, linked_kepoi_name,
        not_koi_reason (empty values if missing).
    :param find_harmonics_if_not_found: passed to find_koi_name (also accept non-1:1 coherent matches).
    :param error_if_not_found: passed to find_koi_name.
    :param use_tce_duration: use tce_duration (hours) as the TCE duration in the timing tolerance.
    :param find_koi_name_kwargs: any other argument of find_koi_name (trigger_duration [days], mes_search,
        get_exact_observed_windows, data_location, rms_tie_threshold, period_relation_kmax, tolerance_rule, ...).
        find_any_target_id_match_if_not_found and use_koi_dispositions_for_ranking are not accepted.
    :returns: the dict of find_koi_name (keys of all_objects: str(tce_plnt_num)). Every entry has, in addition, tce_plnt_num
        (int), tce_period, tce_time0bk, tce_nkoi (number of KOIs on the star, not on this TCE; None if no column),
        not_koi_reason ('' if the TCE is linked to a KOI) and linked_kepoi_name ('' if not). koi_disposition of an entry is
        the linked_koi_disposition of the TCE table. Old tuple (tce_plnt_num, tce_period, tce_time0bk, tce_nkoi,
        not_koi_reason, linked_kepoi_name, is_direct) = these fields of result['match'].
    """
    assert not find_koi_name_kwargs.get('find_any_target_id_match_if_not_found', False)
    rows = tce_table[tce_table['target_id'] == str(target_id).zfill(9)]
    res = find_koi_name(target_id=target_id, period=period, ftt=ftt, koi_table=tce_rows_as_koi_table(rows),
                        find_harmonics_if_not_found=find_harmonics_if_not_found, error_if_not_found=error_if_not_found,
                        use_koi_duration=use_tce_duration, use_koi_dispositions_for_ranking=False, **find_koi_name_kwargs)
    by_number = {int(row['tce_plnt_num']): row for row in rows}
    for entry in res['all_objects'].values():  # the category entries are the same dicts, so they are updated too
        row = by_number[int(float(entry['kepoi_name']))]
        entry.update(tce_plnt_num=int(row['tce_plnt_num']), tce_period=float(row['tce_period']), tce_time0bk=float(row['tce_time0bk']),
                     tce_nkoi=int(row['tce_nkoi']) if 'tce_nkoi' in rows.colnames else None,
                     not_koi_reason=str(row['not_koi_reason']) if 'not_koi_reason' in rows.colnames else '',
                     linked_kepoi_name=str(row['linked_kepoi_name']) if 'linked_kepoi_name' in rows.colnames else '')
    return res

# ----------------------------------------------------------------------------------------------------------------------
# NEW 2026-12-08: chance-coincidence probability of a trigger with catalog objects (timing only). The derivation is in
# Kepler_catalog_paper/notes/chance_coincidence_probability.tex. Null hypothesis: the trigger is unrelated to the
# objects; fixed: the objects (ephemeris, duration), the data coverage, the trigger duration and its number of transits
# n_T; random: the trigger period (all the periods that give n_T transits in the span) and epoch (uniform). The
# probability is computed exactly at every period of a fine grid and integrated over the period.
# ----------------------------------------------------------------------------------------------------------------------

Hole_margin_min_days = 0.75  # days_hole_max of search_pipeline.veto_dist_to_holes (its default, used in run 15)


def _true_runs(mask):
    """Start and end (exclusive) indices of the runs of True in a 1d bool array."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]]).astype(np.int8)
    steps = np.diff(padded)
    return np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)


def _in_intervals(times, starts, ends):
    """Bool array: which times are inside one of the sorted disjoint closed intervals [starts, ends]."""
    times = np.asarray(times, dtype=float)
    idx = np.searchsorted(starts, times, side="right") - 1
    inside = idx >= 0
    inside[inside] = times[inside] <= ends[idx[inside]]
    return inside


def good_time_intervals(trigger_duration, *, times=None, big_hole_masks=None, target_id=None, data_location=None,
                        quarter_times_first=0, hole_margin_min=Hole_margin_min_days):
    """NEW 2026-12-08. The times at which a trigger transit centre "has data", in one of three ways (the first that is given):

    1. "light_curve" (times and big_hole_masks given): the distance-to-hole mask of the search pipeline
       (search_pipeline.veto_dist_to_holes with the run-15 defaults): a cadence is good if it is data (big_hole_masks True;
       holes of at most Max_small_hole cadences are not holes), farther than max(template width, hole_margin_min) from any
       big hole and farther than the template width from both ends of its quarter. The template width is
       ceil(trigger_duration / cadence) cadences, as in the pipeline. Use the masks of the light curve as loaded
       (KeplerLightCurve right after loading), before any object is masked;
    2. "quarters" (target_id and data_location given): the observed Q1-Q16 quarters of the target
       (tce_parameters.get_target_observing_windows_start_end_times; touching quarters are merged), shrunk by
       trigger_duration at both ends of every interval;
    3. "nominal": the nominal mission Q1 start - Q16 end, shrunk by trigger_duration at both ends.

    :param float trigger_duration: trigger (template) duration, days.
    :param times: list over quarters of 1d time arrays, BKJD (KeplerLightCurve.times).
    :param big_hole_masks: list over quarters of 1d bool arrays, True = data (KeplerLightCurve.big_hole_masks).
    :param target_id: Kepler target id (for "quarters").
    :param data_location: data root (for "quarters").
    :param int quarter_times_first: see get_target_observing_windows_start_end_times.
    :param float hole_margin_min: smallest margin around big holes, days.
    :return: dict with level ("light_curve", "quarters" or "nominal"), starts, ends (sorted disjoint intervals, BKJD),
        t_start, t_end (the span in which the trigger transits are counted: first and last time of the data, or of the
        quarters), good_days (total length of the intervals).
    :rtype: dict
    """
    from tce_parameters import Quarter_1_start, Quarter_16_end
    if times is not None and big_hole_masks is not None:
        starts, ends, firsts, lasts = [], [], [], []
        for t, mask in zip(times, big_hole_masks):
            t = np.asarray(t, dtype=float)
            data = np.asarray(mask, dtype=bool) & np.isfinite(t)
            if not np.any(data):
                continue
            dt = float(np.nanmedian(np.diff(t)))
            template_width = int(np.ceil(trigger_duration / dt))
            hole_wing = max(template_width, int(np.round(hole_margin_min / dt)))
            holes = np.flatnonzero(~data)
            index = np.arange(len(t))
            if holes.size:
                pos = np.clip(np.searchsorted(holes, index), 1, holes.size) - 1
                nearest = np.minimum(np.abs(index - holes[pos]), np.abs(index - holes[np.minimum(pos + 1, holes.size - 1)]))
            else:
                nearest = np.full(len(t), np.iinfo(np.int64).max)
            good = data & (nearest > hole_wing)
            good[:template_width] = False
            if template_width > 0:
                good[-template_width:] = False
            run_starts, run_ends = _true_runs(good)
            starts += list(t[run_starts] - dt / 2)
            ends += list(t[run_ends - 1] + dt / 2)
            firsts.append(np.nanmin(t))
            lasts.append(np.nanmax(t))
        order = np.argsort(starts)
        res = {"level": "light_curve", "starts": np.asarray(starts)[order], "ends": np.asarray(ends)[order],
               "t_start": float(min(firsts)), "t_end": float(max(lasts))}
    elif target_id is not None and data_location is not None:
        from tce_parameters import get_target_observing_windows_start_end_times
        q_starts, q_ends = get_target_observing_windows_start_end_times(target_id, location=data_location,
                                                                         quarter_times_first=quarter_times_first)
        q_starts, q_ends = np.asarray(q_starts, dtype=float), np.asarray(q_ends, dtype=float)
        keep = q_ends - q_starts > 2 * trigger_duration
        res = {"level": "quarters", "starts": q_starts[keep] + trigger_duration, "ends": q_ends[keep] - trigger_duration,
               "t_start": float(q_starts[0]), "t_end": float(q_ends[-1])}
    else:
        res = {"level": "nominal", "starts": np.array([Quarter_1_start + trigger_duration]),
               "ends": np.array([Quarter_16_end - trigger_duration]), "t_start": float(Quarter_1_start), "t_end": float(Quarter_16_end)}
    res["good_days"] = float(np.sum(res["ends"] - res["starts"]))
    return res


def _object_centres(obj, t_lo, t_hi):
    """Transit centres of an object (primary, and secondary if obj['secondary_phase'] is set) in [t_lo, t_hi]."""
    period, epoch = obj["period"], obj["epoch"]
    centres = []
    for phase in [0.] + ([obj["secondary_phase"]] if obj.get("secondary_phase") is not None else []):
        e = epoch + phase * period
        n = np.arange(np.ceil((t_lo - e) / period), np.floor((t_hi - e) / period) + 1)
        centres.append(e + n * period)
    return np.sort(np.concatenate(centres))


def _usable(obj):
    return all(np.isfinite(obj[key]) for key in ("period", "epoch", "duration")) and obj["period"] > 0 and obj["duration"] > 0


def observed_coincidences(trigger_period, trigger_ftt, trigger_duration, objects, coverage):
    """NEW 2026-12-08. The coincidences of the trigger with every object, counted as in the chance probability: a trigger
    transit inside [t_start, t_end] of the coverage counts if its centre has data (inside the good-time intervals) and it
    coincides with an object if the centre of a transit of the object (primary, or secondary if secondary_phase is set)
    is within h = (trigger duration + object duration) / 2 of it.

    :param float trigger_period: days.
    :param float trigger_ftt: a trigger mid-time, BKJD.
    :param float trigger_duration: days.
    :param list objects: dicts with name, period, epoch (BKJD), duration (days), secondary_phase (None or phase).
    :param dict coverage: output of good_time_intervals.
    :return: dict with n_trigger_transits (in the span, gaps ignored), trigger_cycles, trigger_times, has_data (bool per
        trigger transit), n_with_data, hits (name -> bool array per trigger transit), n_coincident (name -> number of
        trigger transits with data that coincide), coincident_cycles (name -> list), n_total (trigger transits with data
        that coincide with at least one object), total_cycles.
    :rtype: dict
    """
    t_start, t_end = coverage["t_start"], coverage["t_end"]
    cycles = np.arange(np.ceil((t_start - trigger_ftt) / trigger_period), np.floor((t_end - trigger_ftt) / trigger_period) + 1).astype(np.int64)
    times = trigger_ftt + cycles * trigger_period
    has_data = _in_intervals(times, coverage["starts"], coverage["ends"])
    res = {"n_trigger_transits": int(len(cycles)), "trigger_cycles": cycles, "trigger_times": times, "has_data": has_data,
           "n_with_data": int(np.sum(has_data)), "hits": {}, "n_coincident": {}, "coincident_cycles": {}}
    any_hit = np.zeros(len(cycles), dtype=bool)
    for obj in objects:
        hit = np.zeros(len(cycles), dtype=bool)
        if _usable(obj) and len(cycles):
            h = 0.5 * (trigger_duration + obj["duration"])
            centres = _object_centres(obj, t_start - obj["period"] - h, t_end + obj["period"] + h)
            pos = np.clip(np.searchsorted(centres, times), 1, max(len(centres) - 1, 1))
            if len(centres):
                nearest = np.minimum(np.abs(times - centres[pos - 1]), np.abs(times - centres[np.minimum(pos, len(centres) - 1)]))
                hit = nearest <= h
        res["hits"][obj["name"]] = hit
        res["n_coincident"][obj["name"]] = int(np.sum(hit & has_data))
        res["coincident_cycles"][obj["name"]] = [int(c) for c in cycles[hit & has_data]]
        any_hit |= hit
    res["n_total"] = int(np.sum(any_hit & has_data))
    res["total_cycles"] = [int(c) for c in cycles[any_hit & has_data]]
    return res


def _good_window_pieces(centres, half_widths, coverage):
    """The parts of the windows [centre - h, centre + h] of the object transits that are inside the good-time intervals: a
    trigger transit whose centre is in such a part coincides with the object transit AND has data.

    :return: (lo, hi) arrays of the pieces (absolute times), sorted by lo.
    """
    starts, ends = coverage["starts"], coverage["ends"]
    lo_out, hi_out = [], []
    for c, h in zip(centres, half_widths):
        i0 = max(np.searchsorted(ends, c - h, side="left"), 0)
        i1 = np.searchsorted(starts, c + h, side="right")
        for i in range(i0, i1):
            lo, hi = max(c - h, starts[i]), min(c + h, ends[i])
            if hi > lo:
                lo_out.append(lo)
                hi_out.append(hi)
    order = np.argsort(lo_out)
    return np.asarray(lo_out, dtype=float)[order], np.asarray(hi_out, dtype=float)[order]


def _epoch_measure_by_level(arc_lo_offsets, arc_hi_offsets, period, n_transits, theta_lo, theta_hi):
    """At one trial trigger period: lengths of the set of epochs theta in [theta_lo, theta_hi] with exactly N = 0, 1, ...
    coincident trigger transits. Trigger transit m (m = 0 .. n_transits-1) is at t_start + theta + m * period; a piece
    [t_start + a, t_start + b] (_good_window_pieces) catches it for theta in [a - m * period, b - m * period]. The arcs of
    the same trigger transit are merged, so that every trigger transit counts once. The pieces must be shorter than the
    period.

    :return: 1d array, index = N, value = total length of epochs (days) with that N.
    """
    m0 = np.floor(arc_lo_offsets / period)
    lo, hi = arc_lo_offsets - m0 * period, arc_hi_offsets - m0 * period
    # pieces of the arcs on [0, period), with the index of the trigger transit they belong to
    p_lo = [np.maximum(lo, 0.), lo[lo < 0] + period, np.zeros(np.sum(hi > period))]
    p_hi = [np.minimum(hi, period), np.full(np.sum(lo < 0), period), hi[hi > period] - period]
    p_m = [m0, m0[lo < 0] - 1, m0[hi > period] + 1]
    p_lo, p_hi, p_m = np.concatenate(p_lo), np.concatenate(p_hi), np.concatenate(p_m)
    keep = (p_m >= 0) & (p_m <= n_transits - 1)
    p_lo, p_hi, p_m = np.maximum(p_lo[keep], theta_lo), np.minimum(p_hi[keep], theta_hi), p_m[keep]
    keep = p_hi > p_lo
    p_lo, p_hi, p_m = p_lo[keep], p_hi[keep], p_m[keep]
    total = theta_hi - theta_lo
    if p_lo.size == 0:
        return np.array([total])
    # merge the arcs of the same trigger transit (sorted by transit, then start; an offset per transit keeps the groups apart)
    order = np.lexsort((p_lo, p_m))
    p_lo, p_hi, p_m = p_lo[order], p_hi[order], p_m[order]
    offset = p_m * (2. * period + 1.)
    running_end = np.maximum.accumulate(p_hi + offset)
    new_block = np.ones(p_lo.size, dtype=bool)
    new_block[1:] = p_lo[1:] + offset[1:] > running_end[:-1]
    block = np.cumsum(new_block) - 1
    b_lo = p_lo[new_block]
    b_hi = np.zeros(b_lo.size)
    np.maximum.at(b_hi, block, p_hi)
    # sweep over the merged arcs: number of covering arcs = number of coincident trigger transits
    positions = np.concatenate([b_lo, b_hi])
    steps = np.concatenate([np.ones(b_lo.size, dtype=np.int64), -np.ones(b_hi.size, dtype=np.int64)])
    order = np.argsort(positions, kind="stable")
    level = np.concatenate([[0], np.cumsum(steps[order])])
    lengths = np.diff(np.concatenate([[theta_lo], positions[order], [theta_hi]]))
    return np.bincount(level, weights=lengths)


def _lane_approximation(trigger_duration, obj, k, n_transits, coverage, p_lo, p_hi):
    """Analytic approximation (lane formula with gaps, eq. 'gaps' of the notes) of the chance probability of >= k
    coincident trigger transits with one object (secondary eclipses not included), and the relation that dominates it.

    :return: dict with p_lane (nan if k < 2), dominant_relation ('b/c': P / P_K = b / c) and its share, n_relations
    """
    from math import gcd
    res = {"p_lane": np.nan, "dominant_relation": None, "dominant_share": np.nan, "n_relations": 0}
    if k < 2 or n_transits < 2 or not _usable(obj):
        return res
    t_start, t_span = coverage["t_start"], coverage["t_end"] - coverage["t_start"]
    p_k, h = obj["period"], 0.5 * (trigger_duration + obj["duration"])
    u = 2 * h / p_k
    n = n_transits
    norm = (n + 1) * np.log((n + 1) / n) - (n - 1) * np.log(n / (n - 1))
    contributions = {}
    for c in range(1, n // k + 1):
        if c * u >= 1:
            break
        for b in range(int(np.ceil(c * p_lo / p_k)), int(np.floor(c * p_hi / p_k)) + 1):
            if b < 1 or gcd(b, c) != 1:
                continue
            period = b / c * p_k
            w = max(0., 1 - abs(t_span / period - n))
            if w == 0:
                continue
            theta = 0.5 * (max(0., t_span - n * period) + min(period, t_span - (n - 1) * period))
            times = t_start + theta + np.arange(n) * period
            total = 0.
            for lane in range(c):
                members = np.arange(lane, n, c)
                d = (times[lane] - obj["epoch"] + p_k / 2) % p_k - p_k / 2  # align this lane on the object
                present = np.flatnonzero(_in_intervals(times[members] - d, coverage["starts"], coverage["ends"]))
                for kk, sign in ((k, 1.), (k + 1, -1.)):
                    if present.size >= kk:
                        total += sign * np.sum(1. / (present[kk - 1:] - present[:present.size - kk + 1]))
            if total > 0:
                contributions["{}/{}".format(b, c)] = w * u ** 2 / b * total
    if contributions:
        p = sum(contributions.values()) / norm
        best = max(contributions, key=contributions.get)
        res.update(p_lane=float(min(1., p)), dominant_relation=best, dominant_share=float(contributions[best] / sum(contributions.values())),
                   n_relations=len(contributions))
    else:
        res["p_lane"] = 0.
    return res


def chance_coincidence_probabilities(trigger_period, trigger_ftt, trigger_duration, objects, coverage, *, period_range=None,
                                     points_per_window=20, max_periods=300000, lane_check=True):
    """NEW 2026-12-08. Chance probabilities of the coincidences of a trigger with the objects of its star (timing only),
    see Kepler_catalog_paper/notes/chance_coincidence_probability.tex.

    For every object i: p_i = Pr(N_i >= k_i | unrelated trigger with n_T transits), where k_i is the observed number of
    trigger transits (with data) that coincide with object i (observed_coincidences). For all the objects together:
    p_total = Pr(N_total >= k_total), N_total = trigger transits that coincide with at least one object. The unrelated
    trigger has the observed duration and number of transits n_T in the span [t_start, t_end] of the coverage; its period
    is any period that can give n_T transits and its epoch is uniform; only the epochs that give exactly n_T transits are
    used (at each period this is the triangular weight w(P) of the notes). At every period of a grid in ln P the fraction
    of epochs with N >= k is computed exactly (_epoch_measure_by_level); the grid step is 4 h_min / (points_per_window x
    span), so that the narrowest window of a period relation (about 4 h / span in ln P) has points_per_window points; the
    integral over ln P uses the trapezoid rule. Data: a trigger transit counts only if its centre has data (is inside the
    coverage intervals of good_time_intervals), exactly as in observed_coincidences: the coincidence windows of the object
    transits are cut to the good-time intervals (_good_window_pieces). A trigger transit with several object transits in
    its window counts once.

    :param float trigger_period: days.
    :param float trigger_ftt: a trigger mid-time, BKJD.
    :param float trigger_duration: trigger (template) duration, days.
    :param list objects: dicts with name, period (days), epoch (BKJD), duration (days), secondary_phase (None, or the phase
        of the secondary eclipse, e.g. 0.5, whose intervals are added to the object).
    :param dict coverage: output of good_time_intervals (the same trigger duration).
    :param period_range: None, or (P_min, P_max) days: the trial periods are cut to this range (the search range).
    :param int points_per_window: grid points per narrowest window of a period relation.
    :param int max_periods: largest number of grid periods (the step is enlarged if needed; reported).
    :param bool lane_check: also compute the analytic lane approximation for every object.
    :return: dict with n_trigger_transits, n_with_data, span (t_start, t_end), coverage_level, period_grid (n, min, max,
        step in ln P, limited), objects (name -> dict with n_coincident, coincident_cycles, h_hours, p_chance (p_i; 1 if
        n_coincident = 0), p_chance_ge (list: Pr(N_i >= k) for k = 0..n_T), expected_coincidences (mean N_i), and the lane
        approximation p_lane, dominant_relation, dominant_share), total (the same for all the objects together, without
        the lane approximation), observed (output of observed_coincidences, arrays as lists).
    :rtype: dict
    """
    usable = [o for o in objects if _usable(o)]
    obs = observed_coincidences(trigger_period, trigger_ftt, trigger_duration, objects, coverage)
    n = obs["n_trigger_transits"]
    t_start, t_end = coverage["t_start"], coverage["t_end"]
    t_span = t_end - t_start
    res = {"n_trigger_transits": n, "n_with_data": obs["n_with_data"], "span": [t_start, t_end], "coverage_level": coverage["level"],
           "coverage_good_days": coverage["good_days"], "period_grid": None, "objects": {}, "total": None,
           "observed": {"trigger_cycles": [int(c) for c in obs["trigger_cycles"]], "has_data": [bool(x) for x in obs["has_data"]],
                        "total_cycles": obs["total_cycles"]}}
    sets = [(o["name"], [o]) for o in usable] + ([("total", usable)] if usable else [])
    for name, _ in sets:
        k = obs["n_total"] if name == "total" else obs["n_coincident"][name]
        entry = {"n_coincident": k, "coincident_cycles": obs["total_cycles"] if name == "total" else obs["coincident_cycles"][name],
                 "n_with_data": obs["n_with_data"], "p_chance": np.nan, "p_chance_ge": None, "expected_coincidences": np.nan}
        if name == "total":
            res["total"] = entry
        else:
            obj = next(o for o in usable if o["name"] == name)
            entry.update(h_hours=0.5 * (trigger_duration + obj["duration"]) * 24, object_period=obj["period"],
                         secondary_included=obj.get("secondary_phase") is not None, period_ratio=trigger_period / obj["period"])
            res["objects"][name] = entry
    for o in objects:
        if not _usable(o):
            res["objects"][o["name"]] = {"n_coincident": 0, "coincident_cycles": [], "n_with_data": obs["n_with_data"], "p_chance": np.nan, "p_chance_ge": None,
                                         "expected_coincidences": np.nan, "error": "no usable period, epoch or duration"}
    if n < 1 or not usable:
        return res

    # trial periods: all the periods that can give n transits in the span (cut to period_range)
    p_lo = t_span / (n + 1)
    p_hi = t_span / (n - 1) if n > 1 else (period_range[1] if period_range is not None else 10 * t_span)
    if period_range is not None:
        p_lo, p_hi = max(p_lo, period_range[0]), min(p_hi, period_range[1])
    h_min = min(0.5 * (trigger_duration + o["duration"]) for o in usable)
    step = 4 * h_min / (points_per_window * t_span)
    n_grid = int(np.ceil(np.log(p_hi / p_lo) / step)) + 1
    limited = n_grid > max_periods
    n_grid = min(n_grid, max_periods)
    ln_p = np.linspace(np.log(p_lo), np.log(p_hi), n_grid)
    res["period_grid"] = {"n_periods": int(n_grid), "p_min": float(p_lo), "p_max": float(p_hi),
                          "step_ln_p": float(ln_p[1] - ln_p[0]) if n_grid > 1 else np.nan, "limited_by_max_periods": bool(limited)}
    trap = np.full(n_grid, ln_p[1] - ln_p[0] if n_grid > 1 else 1.)
    trap[[0, -1]] /= 2

    # the coincidence windows of the object transits, cut to the good times (a trigger transit counts if its centre is in
    # one of these pieces); independent of the trial period
    prepared = []
    for name, objs in sets:
        los, his = [], []
        for o in objs:
            h = 0.5 * (trigger_duration + o["duration"])
            centres = _object_centres(o, t_start - h, t_end + h)
            lo, hi = _good_window_pieces(centres, np.full(centres.size, h), coverage)
            los.append(lo - t_start)
            his.append(hi - t_start)
        prepared.append((name, np.concatenate(los), np.concatenate(his)))
    accum = {name: np.zeros(n + 2) for name, _, _ in prepared}
    norm = 0.
    for weight, lp in zip(trap, ln_p):
        period = np.exp(lp)
        theta_lo, theta_hi = max(0., t_span - n * period), min(period, t_span - (n - 1) * period)
        if theta_hi <= theta_lo:
            continue
        norm += weight * (theta_hi - theta_lo) / period
        for name, arc_lo, arc_hi in prepared:
            by_level = _epoch_measure_by_level(arc_lo, arc_hi, period, n, theta_lo, theta_hi)
            ge = np.cumsum(by_level[::-1])[::-1]  # measure of N >= k, k = 0 .. len-1
            accum[name][:ge.size] += weight * ge / period
    for name, _, _ in prepared:
        p_ge = accum[name] / norm if norm > 0 else np.full(n + 2, np.nan)
        p_ge = np.minimum(p_ge[:n + 1], 1.)
        entry = res["total"] if name == "total" else res["objects"][name]
        k = entry["n_coincident"]
        entry.update(p_chance=float(p_ge[k]) if k <= n else 0., p_chance_ge=[float(v) for v in p_ge],
                     expected_coincidences=float(np.sum(p_ge[1:])))
        if lane_check and name != "total":
            obj = next(o for o in usable if o["name"] == name)
            entry.update(_lane_approximation(trigger_duration, obj, k, n, coverage, p_lo, p_hi))
    res["normalization_numeric"] = float(norm)
    res["normalization_analytic"] = float((n + 1) * np.log((n + 1) / n) - (n - 1) * np.log(n / (n - 1))) if n > 1 else np.nan
    return res


def nearest_period_relation(trigger_period, object_period, n_transits, k):
    """NEW 2026-12-08. The simplest ratio b/c (P_trig / P_object ~ b / c, c <= n_transits / max(k, 1)) close to the observed
    one, and the slip of a lane over the data, |c P_trig - b P_object| x (n_transits / c) (days): a relation with a slip
    smaller than the coincidence window keeps the lanes on the object transits.

    :return: dict with ratio, b, c, slip_days
    """
    from fractions import Fraction
    if not (np.isfinite(object_period) and object_period > 0):
        return None
    ratio = trigger_period / object_period
    frac = Fraction(ratio).limit_denominator(max(1, int(n_transits // max(k, 1))))
    b, c = frac.numerator, frac.denominator
    return {"ratio": float(ratio), "b": int(b), "c": int(c), "slip_days": float(abs(c * trigger_period - b * object_period) * n_transits / c)}


# ----------------------------------------------------------------------------------------------------------------------
# NEW 2026-12-08: vetting information in plain words (flag meanings from Thompson et al. 2018, ApJS 235, 38, App. A and
# Table 3; KOI flags from the cumulative KOI table: koi_fpflag_nt/ss/co/ec, koi_comment = the robovetter minor flags)
# ----------------------------------------------------------------------------------------------------------------------

Major_flags = {
    "nt": ("not transit-like", "not transit-like: the signal is not a transit (noise, systematics, stellar variability)"),
    "ss": ("stellar eclipse", "stellar eclipse: the signal is an eclipsing binary (secondary eclipse, V shape, odd/even depths)"),
    "co": ("centroid offset", "centroid offset: the signal comes from another star (the light centroid moves in transit)"),
    "ec": ("ephemeris match", "ephemeris match: the same period and epoch as another star, i.e. contamination from it"),
}

# minor flag (without the _DV/_ALT suffix) -> (short words, explanation)
Minor_flags = {
    "LPP": ("shape not transit-like", "the transit shape is not planet-like (LPP metric above threshold)"),
    "MOD_NONUNIQ": ("not significant over red noise", "the primary event is not significant compared with the systematic noise of the light curve (Model-shift 1)"),
    "MOD_TER": ("not unique (tertiary event)", "the primary event is not unique: another event of similar significance is in the folded light curve (Model-shift 2)"),
    "MOD_POS": ("not unique (positive event)", "the primary event is not unique compared with positive-going events (Model-shift 3)"),
    "MOD_SEC": ("secondary eclipse seen", "a significant secondary eclipse is seen in the folded light curve (Model-shift 4-6)"),
    "MOD_ODDEVEN": ("odd/even transits differ", "the odd and even transits have different significance (Model-shift odd/even statistic)"),
    "DEPTH_ODDEVEN": ("odd/even depths differ", "the depths of the odd and even transits differ"),
    "DEEP_V_SHAPED": ("deep V-shaped", "deep V-shaped transit: radius ratio and impact parameter of an eclipsing binary"),
    "HAS_SEC_TCE": ("has a secondary-eclipse TCE", "another TCE of the star has the same period and another epoch: it is the secondary eclipse of this one"),
    "IS_SEC_TCE": ("is a secondary eclipse", "this TCE has the period of a previous TCE of the star and another epoch: it is the secondary eclipse of an eclipsing binary"),
    "SWEET_EB": ("EB out-of-eclipse variability", "sinusoidal variability at the TCE period, weaker than the transit: out-of-eclipse variability of an eclipsing binary"),
    "SWEET_NTL": ("stellar variability", "sinusoidal variability at the TCE period, stronger than the transit: stellar variability, not a transit"),
    "INCONSISTENT_TRANS": ("dominated by one event", "the MES is dominated by one large single event (period > 90 days)"),
    "ALL_TRANS_CHASES": ("individual transits unreliable", "the shapes of the individual transits are not reliable (Chases metric of the TCE)"),
    "TRANS_GAPPED": ("transits in gaps", "too many of the transits fall in data gaps"),
    "RESIDUAL_TCE": ("residual of another TCE", "the same period and epoch as a previous TCE: a residual of it"),
    "SAME_NTL_PERIOD": ("period of a not-transit-like TCE", "the same period as a previous not-transit-like TCE of the star"),
    "NO_FITS": ("transit fits failed", "both transit fits failed to converge: the signal is not transit-shaped"),
    "EPHEM_MATCH": ("ephemeris match", "the same ephemeris as a source that can contaminate this star"),
    "HALO_GHOST": ("halo/ghost contamination", "the transit is stronger outside the aperture: contamination from a distant source (ghost diagnostic)"),
    "CENT_RESOLVED_OFFSET": ("on a resolved nearby star", "centroid offset: the transit is on a star resolved from the target"),
    "CENT_UNRESOLVED_OFFSET": ("centroid shifts in transit", "a statistically significant centroid shift during transit: the source is not the target"),
    "CENT_KIC_POS": ("offset from KIC position", "the centroid offset is measured from the KIC position of the star (informational)"),
    "CENT_FEW_DIFFS": ("few difference images", "fewer than 3 good difference images: the centroid tests are weak"),
    "CENT_FEW_MEAS": ("few centroid measurements", "centroid offsets measured in fewer than 3 difference images"),
    "CENT_NOFITS": ("no centroid fit", "no transit model fit, so no difference images (typical for deep eclipsing binaries)"),
    "CENT_SATURATED": ("saturated star", "the star is saturated: the centroid tests are not reliable"),
    "CENT_UNCERTAIN": ("centroid offset uncertain", "the significance of the centroid offset cannot be measured precisely"),
    "CENT_CROWDED": ("crowded field", "several stellar images in the difference image: no reliable centroid"),
    "CENT_INVERT_DIFF": ("inverted difference image", "a difference image shows brightening in transit: centroid result not trusted"),
    "SEASONAL_DEPTH": ("depth varies by season", "the depth differs between seasons: light contamination (informational)"),
    "PLANET_IN_STAR": ("orbit inside the star", "the fitted orbit is smaller than the stellar radius (informational)"),
    "PLANET_OCCULT": ("planet occultation", "the secondary eclipse can be a planetary occultation (kept as a candidate)"),
    "PLANET_PERIOD_IS_HALF": ("true period may be half", "the secondary has the depth of the primary: the true period may be half"),
    "PERIOD_ALIAS": ("period alias", "the period may be N >= 3 times the true period (informational)"),
}

Individual_transit_metrics = {
    "RUBBLE": "missing data", "MARSHALL": "shape of an artifact", "CHASES": "comparable nearby SES peaks",
    "SKYE": "rolling-band artifact (same time on the CCD)", "ZUMA": "brightening instead of dimming", "TRACKER": "ephemeris slip",
}


def explain_minor_flags(comment):
    """NEW 2026-12-08. Plain words for a robovetter comment string (minor flags joined by '---', as koi_comment and the
    robovetter output files).

    :param comment: the comment string ('' / None / 'NO_COMMENT' for none).
    :return: (short phrases (list), explanations (list)), without repetitions (the DV and ALT versions are one flag).
    """
    if comment is None or str(comment).strip() in ("", "NO_COMMENT", "nan", "--"):
        return [], []
    short, long = [], []
    for flag in str(comment).strip().split("---"):
        flag = flag.strip()
        if not flag:
            continue
        if flag.startswith("INDIV_TRANS_") or flag.startswith("INDI_TRANS_"):
            metrics = flag.split("_TRANS_", 1)[1].split("_")
            words = [Individual_transit_metrics.get(m, m.lower()) for m in metrics]
            s = "individual transits rejected"
            e = "individual transits were removed ({}) and then the TCE was no longer significant or had fewer than 3 transits".format(", ".join(words))
        else:
            base = flag
            for suffix in ("_DV", "_ALT"):
                if base.endswith(suffix):
                    base = base[:-len(suffix)]
            s, e = Minor_flags.get(base, (flag.lower(), flag))
        if s not in short:
            short.append(s)
            long.append(e)
    return short, long


def read_robovetter_output(file):
    """NEW 2026-12-08. The DR25 robovetter output (kplr_dr25_obs_robovetter_output.txt of github.com/nasa/kepler-robovetter):
    columns TCE (KIC-planet number), score, disposition (PC/FP), not-transit-like, stellar-eclipse, centroid-offset,
    ephemeris-match flags, minor flags.

    :param str file: path of the file.
    :return: dict (target_id 9 characters, tce_plnt_num int) -> dict with score, disposition, nt, ss, co, ec, comment.
    :rtype: dict
    """
    res = {}
    with open(file) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            kic, number = parts[0].split("-")
            res[(kic.zfill(9), int(number))] = {"score": float(parts[1]), "disposition": parts[2], "nt": int(parts[3]),
                                                 "ss": int(parts[4]), "co": int(parts[5]), "ec": int(parts[6]),
                                                 "comment": parts[7] if len(parts) > 7 else ""}
    return res


def vetting_summary(disposition, flags=None, comment=None, score=None, pdisposition=None, source=""):
    """NEW 2026-12-08. Plain-language vetting of a KOI or TCE.

    :param str disposition: CONFIRMED / CANDIDATE / FALSE POSITIVE (KOI), PC / FP (robovetter), or NOT KOI.
    :param dict flags: nt, ss, co, ec (0/1) or None.
    :param comment: minor flags string or None.
    :param score: disposition score or None.
    :param pdisposition: KOI disposition from the Kepler data alone (koi_pdisposition) or None.
    :param str source: where the vetting comes from (e.g. 'cumulative KOI table', 'DR25 robovetter').
    :return: dict with short (one line for the plots), explanation (full sentences for the json), major_flags (list of
        words), minor_flags (list of short phrases), score, disposition, pdisposition, comment, source.
    :rtype: dict
    """
    disposition = "" if disposition is None else str(disposition).strip()
    majors = [Major_flags[key] for key in ("nt", "ss", "co", "ec") if flags and flags.get(key) == 1]
    minor_short, minor_long = explain_minor_flags(comment)
    words = {"FALSE POSITIVE": "false positive", "FP": "robovetter false positive", "CANDIDATE": "candidate",
             "PC": "robovetter planet candidate", "CONFIRMED": "confirmed planet", "NOT KOI": "TCE, not a KOI"}.get(disposition.upper(), disposition.lower())
    short = words
    if majors:
        short += ": " + ", ".join(m[0] for m in majors)
    if score is not None and np.isfinite(score):
        short += " (score {:.2f})".format(score)
    if minor_short:
        short += "; " + ", ".join(minor_short)
    explanation = []
    if disposition.upper() == "CANDIDATE":
        explanation.append("A candidate: no test found it to be a false positive, but it is not confirmed; the catalogs do not give "
                           "a reason why it is not confirmed (confirmation and statistical validation are done outside the KOI catalog).")
    if disposition.upper() == "FALSE POSITIVE" and not majors:
        explanation.append("A false positive without a major flag in the table (dispositioned by follow-up or by hand).")
    explanation += ["Major flag: " + m[1] + "." for m in majors]
    explanation += ["Minor flag: " + e + "." for e in minor_long]
    if pdisposition and str(pdisposition).strip().upper() != disposition.upper():
        explanation.append("Disposition from the Kepler data alone: {}.".format(str(pdisposition).strip().lower()))
    return {"short": short, "explanation": " ".join(explanation), "major_flags": [m[0] for m in majors], "minor_flags": minor_short,
            "score": None if score is None or not np.isfinite(score) else float(score), "disposition": disposition,
            "pdisposition": None if pdisposition is None else str(pdisposition), "comment": "" if comment is None else str(comment),
            "source": source}


def coincidence_story(name, entry, chance, vetting=None, trigger_period=None):
    """NEW 2026-12-08. One or two sentences that tell the coincidence of a trigger with an object, built by fixed rules from
    the numbers (no judgement): the period relation and phase (find_koi_name entry), the observed coincident trigger
    transits and their chance probability (chance_coincidence_probabilities), and the vetting of the object.

    :param str name: object name (KOI name or 'TCE n').
    :param dict entry: the find_koi_name / find_tce_match entry of the object (category, period_relation, koi_period).
    :param dict chance: the entry of the object in chance_coincidence_probabilities()['objects'] (or None).
    :param dict vetting: vetting_summary of the object (or None).
    :param float trigger_period: days.
    :return: the story (str).
    """
    p_obj = entry.get("koi_period", np.nan) if entry else np.nan
    rel = entry.get("period_relation") if entry else None
    k = chance["n_coincident"] if chance else (entry.get("n_coincident", 0) if entry else 0)
    n = chance.get("n_with_data") if chance and chance.get("n_with_data") is not None else None
    counts = "{}/{}".format(k, n) if n is not None else str(k)
    p = chance.get("p_chance") if chance else None
    flags = set(vetting["major_flags"]) if vetting else set()
    minors = set(vetting["minor_flags"]) if vetting else set()
    is_eb = "stellar eclipse" in flags or {"secondary eclipse seen", "has a secondary-eclipse TCE", "deep V-shaped"} & minors
    is_sec = "is a secondary eclipse" in minors
    if rel is not None and rel["same_phase"]:
        if rel["k"] == 1:
            text = "Same period and phase as {}: {} trigger transits coincide with its transits; the trigger is {}".format(name, counts, name)
            text += ", which is itself the secondary eclipse of an eclipsing binary" if is_sec else ""
        elif rel["relation"] == "P_trig = k P":
            text = "Trigger period = {} x the period of {} ({:.4g} d), same phase: every trigger transit falls on a transit of {} ({}); " \
                   "the trigger is {} folded at {} times its period".format(rel["k"], name, p_obj, name, counts, name, rel["k"])
        else:
            text = "Period of {} = {} x the trigger period, same phase: every transit of {} falls on a trigger transit, i.e. 1 trigger " \
                   "transit in {} ({} coincide)".format(name, rel["k"], name, rel["k"], counts)
    elif rel is not None:
        p_short = p_obj if rel["relation"] == "P_trig = k P" else trigger_period
        near_half = p_short is not None and abs(abs(rel["phase"]) - 0.5) <= rel["tolerance_hours"] / 24 / p_short
        if rel["k"] == 1:
            text = "Same period as {} but at phase {:.3f} of it".format(name, rel["phase"] % 1)
        elif rel["relation"] == "P_trig = k P":
            text = "Trigger period = {} x the period of {} ({:.4g} d), at phase {:.3f} of its period".format(rel["k"], name, p_obj, rel["phase"] % 1)
        else:
            text = "Period of {} = {} x the trigger period, at phase {:.3f} of the trigger period".format(name, rel["k"], rel["phase"] % 1)
        if near_half:
            text += ": at the time of the secondary eclipse of a circular eclipsing binary"
            text += " ({} is flagged as an eclipsing binary)".format(name) if is_eb else ""
        text += "; {} trigger transits coincide with its primary transits".format(counts) if k else "; no trigger transit falls on its primary transits"
    elif k > 0:
        text = "{} trigger transits coincide with transits of {} (P = {:.4g} d), with no period relation".format(counts, name, p_obj)
    else:
        return "No trigger transit coincides with {} (P = {:.4g} d); no period relation.".format(name, p_obj)
    if p is not None and np.isfinite(p) and k > 0:
        text += "; chance probability of {} or more coincidences: p = {:.2g}".format(k, p)
        if chance.get("secondary_included"):
            text += " (secondary eclipses included)"
    text += "."
    if vetting:
        text += " {}: {}.".format(name, vetting["short"])
    return text


def find_ephemeris_match(target_id, period, ftt, target_ids_pool, periods_pool, ftts_pool,
                         atol_period=0.05, atol_ftt=0.2, find_harmonics_if_not_found=False,
                         inv_harm_min=8, harm_max=4, max_harm_denominator=3,
                         find_any_target_id_match_if_not_found=False, error_if_not_found=True):
    """
    Find matching transit ephemerides in a candidate pool.

    Matching priority:
    1. Same target ID, period, and transit epoch modulo the period.
    2. Integer and inverse-integer period harmonics.
    3. Non-integer rational period harmonics.
    4. Any candidate with the same target ID, if enabled.

    The harmonic ratio is defined as candidate period / reference period.
    Scalar queries return a single result; array queries return a list.

    :param target_id: Reference target identifier(s).
    :type target_id: str or int or array_like
    :param period: Reference orbital period(s).
    :type period: float or array_like
    :param ftt: Reference transit epoch(s).
    :type ftt: float or array_like
    :param target_ids_pool: Pool of target identifiers.
    :type target_ids_pool: array_like
    :param periods_pool: Pool of orbital periods.
    :type periods_pool: array_like
    :param ftts_pool: Pool of transit epochs.
    :type ftts_pool: array_like
    :param atol_period: Absolute period tolerance.
    :type atol_period: float
    :param atol_ftt: Absolute epoch tolerance.
    :type atol_ftt: float
    :param find_harmonics_if_not_found: Whether to search for harmonic matches.
    :type find_harmonics_if_not_found: bool
    :param inv_harm_min: Maximum inverse integer harmonic.
    :type inv_harm_min: int
    :param harm_max: Maximum harmonic numerator.
    :type harm_max: int
    :param max_harm_denominator: Maximum rational harmonic denominator.
    :type max_harm_denominator: int
    :param find_any_target_id_match_if_not_found: Return all same-target indices as fallback.
    :type find_any_target_id_match_if_not_found: bool
    :param error_if_not_found: Raise ValueError when no match exists.
    :type error_if_not_found: bool
    :returns: Index for a direct match; tuple (index, period, ftt, harmonic)
        for a harmonic match; array of indices for same-target fallback;
        None if unmatched. Returns a list for array queries.
    :rtype: int or tuple or numpy.ndarray or None or list
    :raises ValueError: If inputs are invalid or no match is found when errors are enabled.
    """
    from fractions import Fraction
    target_ids_pool = np.asarray(target_ids_pool)
    periods_pool = np.asarray(periods_pool, dtype=float)
    ftts_pool = np.asarray(ftts_pool, dtype=float)

    if not (target_ids_pool.ndim == periods_pool.ndim == ftts_pool.ndim == 1
            and len(target_ids_pool) == len(periods_pool) == len(ftts_pool)):
        raise ValueError("Pool arrays must be one-dimensional and have equal lengths.")
    if atol_period < 0 or atol_ftt < 0:
        raise ValueError("Tolerances must be nonnegative.")
    if inv_harm_min < 1 or harm_max < 1 or max_harm_denominator < 1:
        raise ValueError("Harmonic limits must be positive integers.")

    target_ids = np.asarray(target_id)
    periods = np.asarray(period, dtype=float)
    ftts = np.asarray(ftt, dtype=float)
    scalar_input = target_ids.ndim == periods.ndim == ftts.ndim == 0

    try:
        target_ids, periods, ftts = np.broadcast_arrays(target_ids, periods, ftts)
    except ValueError as exc:
        raise ValueError("target_id, period, and ftt must have broadcast-compatible shapes.") from exc

    if np.any(~np.isfinite(periods)) or np.any(periods <= 0):
        raise ValueError("All reference periods must be positive and finite.")
    if np.any(~np.isfinite(ftts)):
        raise ValueError("All reference transit epochs must be finite.")

    # Generate unique harmonic ratios, prioritizing integer harmonics.
    integer_ratios = [(n, 1) for n in range(2, harm_max + 1)]
    integer_ratios += [(1, n) for n in range(2, inv_harm_min + 1)]

    rational_ratios = set()
    for numerator in range(2, harm_max + 1):
        for denominator in range(2, max_harm_denominator + 1):
            fraction = Fraction(numerator, denominator)
            if fraction.numerator > 1 and fraction.denominator > 1:
                rational_ratios.add((fraction.numerator, fraction.denominator))
    rational_ratios = sorted(rational_ratios)

    valid_pool = np.isfinite(periods_pool) & (periods_pool > 0) & np.isfinite(ftts_pool)

    def match_single(target_id, period, ftt):
        """
        Match one reference ephemeris against the pool.

        :param target_id: Reference target identifier.
        :type target_id: str or int
        :param period: Reference orbital period.
        :type period: float
        :param ftt: Reference transit epoch.
        :type ftt: float
        :returns: Matching index, harmonic tuple, fallback indices, or None.
        :rtype: int or tuple or numpy.ndarray or None
        :raises ValueError: If no match exists and error_if_not_found is True.
        """
        target_mask = target_ids_pool == target_id
        valid_mask = target_mask & valid_pool

        def best_match(numerator, denominator):
            """
            Find the best candidate for a specified period ratio.

            :param numerator: Numerator of candidate/reference period ratio.
            :type numerator: int
            :param denominator: Denominator of candidate/reference period ratio.
            :type denominator: int
            :returns: Index and matching residuals, or None.
            :rtype: tuple or None
            """
            expected_period = period * numerator / denominator
            period_residual = np.abs(periods_pool - expected_period)
            indices = np.flatnonzero(valid_mask & (period_residual <= atol_period))
            if indices.size == 0:
                return None

            cycles = (period / denominator + periods_pool[indices] / numerator) / 2
            residuals = np.abs(np.remainder(ftts_pool[indices] - ftt + cycles / 2, cycles) - cycles / 2)
            matched = residuals <= atol_ftt
            if not np.any(matched):
                return None

            indices = indices[matched]
            residuals = residuals[matched]
            best = np.lexsort((period_residual[indices], residuals))[0]
            return int(indices[best]), float(residuals[best]), float(period_residual[indices[best]])

        # 1. Direct ephemeris match.
        result = best_match(1, 1)
        if result is not None:
            return result[0]

        if find_harmonics_if_not_found:
            # 2. Integer and inverse-integer harmonics.
            for ratios in (integer_ratios, rational_ratios):
                matches = [(best_match(n, d), n, d) for n, d in ratios]
                matches = [(match, n, d) for match, n, d in matches if match is not None]
                if matches:
                    match, numerator, denominator = min(
                        matches, key=lambda item: (item[0][1], item[0][2])
                    )
                    index = match[0]
                    harmonic = f"{numerator}/{denominator}" if denominator != 1 else str(numerator)
                    return index, float(periods_pool[index]), float(ftts_pool[index]), harmonic

        # 3. Same-target fallback.
        if find_any_target_id_match_if_not_found:
            indices = np.flatnonzero(target_mask)
            if indices.size:
                return indices

        if error_if_not_found:
            raise ValueError(f"No ephemeris match found for target_id={target_id}, period={period}, ftt={ftt}.")
        return None

    results = [match_single(tid, per, epoch) for tid, per, epoch in
               zip(target_ids.flat, periods.flat, ftts.flat)]
    return results[0] if scalar_input else results



def find_keys(dict_to_search, str_to_find):
    return [key for key in dict_to_search.keys() if str_to_find in key]


def get_koi_ttv_dicts(kepler_id, koi_dict_file=locs.Koi_dict_file, ttv_dict_file=locs.Ttv_dict_file):
    import pickle
    with open(koi_dict_file, 'rb') as koi_catalog_dict_file:
        koi_info_dict = pickle.load(koi_catalog_dict_file)
    target_id = str(kepler_id).rjust(9, '0')

    is_koi = False
    koi_dict = {}
    ttv_dict = {}
    if target_id in koi_info_dict['kepid']:
        is_koi = True
        inds = np.where(np.array(koi_info_dict['kepid']) == target_id)[0]
        for ind in inds:
            for key in koi_info_dict:
                if key != 'kepid':
                    if key not in koi_dict:
                        koi_dict[key] = []
                    koi_dict[key].append(koi_info_dict[key][ind])

        with open(ttv_dict_file, 'rb') as ttv_catalog_dict_file:
            ttv_info_dict = pickle.load(ttv_catalog_dict_file)
        for koi_name in koi_dict['kepoi_name']:
            koi_inds = np.where((np.array(ttv_info_dict['KOI']) == str(float(koi_name[1:])))
                                & (np.array(ttv_info_dict['kepid']) == target_id))[0]
            if len(koi_inds) > 0:
                for key in ttv_info_dict:
                    if key != 'kepid':
                        if key not in ttv_dict:
                            ttv_dict[key] = []
                        ttv_dict[key].append(np.array(ttv_info_dict[key])[koi_inds])
        # Units of Kepler times : unit = 'BJD - 2454833'
        # Units in the TTV catalog :  BJD-2454900
        if 'T' in ttv_dict.keys():  # it may be not there if the object is koi but not ttv
            for j in range(len(ttv_dict['T'])):
                ttv_dict['T'][j] = ttv_dict['T'][j].astype(float) + 2454900 - 2454833
    return is_koi, koi_dict, ttv_dict


def read_kepler_tce_table(kepler_tce_table_file=locs.Kepler_tce_table_file, return_headers=True):
    """
    '# COLUMN kepid:          KepID\n',
    '# COLUMN tce_plnt_num:   Planet Number\n',
    '# COLUMN tce_period:     Orbital Period [days]\n',
    '# COLUMN tce_time0bk:    Transit Epoch [BKJD]\n',
    '# COLUMN tce_ror:        Planet-Star Radius Ratio\n',
    '# COLUMN tce_duration:   Transit Duration [hrs]\n',
    '# COLUMN tce_depth:      Transit Depth [ppm]\n',
    '# COLUMN tce_model_snr:  Transit Signal-to-Noise (SNR)\n',
    '# COLUMN tce_prad:       Planetary Radius [Earth radii]\n',
    '# COLUMN tce_max_mult_ev: Multiple Event Statistic (MES)\n',
    '# COLUMN boot_fap:       Bootstrap False Alarm Probability\n',
    '# COLUMN boot_mesthresh: Bootstrap MES Threshold\n'
    """
    with open(kepler_tce_table_file, 'r') as table_tce_file:
        tce_table = table_tce_file.readlines()
    tce_table = [line for line in tce_table if line.strip()[0] != '#']
    headers = (tce_table[0].strip()).split(',')
    tce_table = tce_table[1:]  # remove header
    tce_table = [(line.strip()).split(',') for line in tce_table]
    if return_headers:
        return tce_table, headers
    else:
        return tce_table


def get_kepler_tce_dict(kepler_id, kepler_tce_table_file=locs.Kepler_tce_table_file):
    # ################################################################################################################
    # TCEs
    tce_table, headers = read_kepler_tce_table(kepler_tce_table_file=kepler_tce_table_file, return_headers=True)
    target_id = str(kepler_id).rjust(9, '0')

    tce_kids = np.array([line[headers.index('kepid')].rjust(9, '0') for line in tce_table])
    is_tce = False
    tce_dict = {}
    if target_id in tce_kids:
        is_tce = True
        indices = np.where(tce_kids == target_id)[0]
        for ind in indices:
            for i_key, key in enumerate(headers):
                if key != 'kepid':
                    if key not in tce_dict:
                        tce_dict[key] = []
                    tce_dict[key].append(tce_table[ind][i_key])
    return is_tce, tce_dict


def test_gaia_table(table):
    # Some columns are masked columns, so they have fields `data` and `mask`. We use True for bad
    # because the masked will be automatically replaced by False, and the masked
    # cannot be classified as bad because there is just no information.

    res_masks = []
    res_reasons = []
    res_masks.append(table['phot_bp_rp_excess_factor'] > 3.)
    res_reasons.append('phot_bp_rp_excess_factor')
    if hasattr(table['ruwe'], 'mask'):
        res_masks.append(table['ruwe'].filled(0).data > 1.37)
    else:
        res_masks.append(table['ruwe'] > 1.37)
    res_reasons.append('ruwe')
    res_masks.append((table['astrometric_excess_noise'] > 0) & (table['astrometric_excess_noise_sig'] > 2.))
    res_reasons.append('astrometric_excess_noise')
    if hasattr(table['radial_velocity_error'], 'mask'):
        radial_velocity_error = table['radial_velocity_error'].filled(0)
    else:
        radial_velocity_error = table['radial_velocity_error']
    if hasattr(table['rv_chisq_pvalue'], 'mask'):
        rv_chisq_pvalue = table['rv_chisq_pvalue'].filled(1e20)
    else:
        rv_chisq_pvalue = table['rv_chisq_pvalue']
    if hasattr(table['rv_renormalised_gof'], 'mask'):
        rv_renormalised_gof = table['rv_renormalised_gof'].filled(0)
    else:
        rv_renormalised_gof = table['rv_renormalised_gof']
    res_masks.append((radial_velocity_error.data > 10.) | ((rv_chisq_pvalue.data < 0.01)
                                                           & (rv_renormalised_gof.data > 4)))  # & (table['rv_nb_transits'] >= 10) ))
    res_reasons.append('radial_velocity')
    res_masks.append(table['non_single_star'] != 0)
    res_reasons.append('non_single_star')
    res_masks.append(table['phot_variable_flag'] != 'NOT_AVAILABLE')
    res_reasons.append('phot_variable')

    return res_masks, res_reasons


# #####################################################################################################################
# FUNCTIONS TO WORK WITH KIC (Kepler Input Catalog)
# Were designed to get sky coordinates of villanova stars which were not well identified in Gaia
# #####################################################################################################################

def hms2deg(hh, mm, ss):
    """
    to go from hours, minutes, seconds to degrees
    """
    return (hh * 60 * 60 + mm * 60 + ss) / (24 * 60 * 60) * 360


def degamasec2deg(deg, am, asec):
    return deg + am / 60 + asec / 3600


Kic_retrieval_fields = (
    ('kic_kepler_id', 'target_id'),
    ('kic_degree_ra', 'ra'),
    ('kic_dec', 'dec'),
    ('kic_pmra', 'pmra'),
    ('kic_pmdec', 'pmdec'),
    ('kic_kepmag', 'kepmag'),
    ('kic_gmag', 'phot_g_mean_mag'),
    ('kic_variable', 'phot_variable_flag'),
    ('kic_teff', 'teff'),
    ('kic_logg', 'logg'),
    ('kic_feh', 'feh'),
    ('kic_radius', 'radius'),
    ('kic_pq', 'phot_quality'),
    ('kic_parallax', 'parallax'))

Villanova_table_fields = tuple([f[1] for f in Kic_retrieval_fields] + ['period', 't0'])


def query_kic(target_id_list, return_table=True,
              saving_file=locs.Villanova_kic_query_relevant_file,
              saving_folder=None, saving_filename='kic_query_out.txt',
              save_table_to_file=True, table_file=None, table_filename='kic_query_table.ecsv',
              table_folder=None,
              kic_retrieval_fields=Kic_retrieval_fields):
    """

    """
    import urllib.request
    import os
    if saving_file is None:
        if saving_folder is None:
            saving_folder = os.getcwd()
        saving_file = os.path.join(saving_folder, saving_filename)

    chunk_len = 200
    if len(target_id_list) > chunk_len:
        target_id_chunks = [target_id_list[i:i + chunk_len] for i in range(0, len(target_id_list), chunk_len)]
    else:
        target_id_chunks = [target_id_list]

    objects_table = None
    for i_ch, tids_chunk in enumerate(target_id_chunks):
        kic_ids_str = ','.join(tids_chunk)
        url = 'https://archive.stsci.edu/kepler/kic10/search.php?&outputformat=CSV&action=Search'
        # url += '&kic_kepler_id='+str(kic_kepler_id)
        url += '&kic_kepler_id=' + str(kic_ids_str)
        url += '&selectedColumnsCsv=' + ','.join([f[0] for f in kic_retrieval_fields])
        # FOR SOME REASON, IF I SPECIFY kic_ra, IT GIVES ANSWER IN DECIMAL HOURS, AND
        # kic_degree_ra GIVES IN hh mm ss.
        res = urllib.request.urlretrieve(url, saving_file)

        objects_table_1 = build_kic_table_from_query_result(
            query_result_file=saving_file, kic_retrieval_fields=kic_retrieval_fields,
            save_table_to_file=False, table_file=table_file,
            table_filename=table_filename, table_folder=table_folder)
        if i_ch == 0:
            objects_table = objects_table_1
        else:
            objects_table = vstack([objects_table, objects_table_1])
        os.remove(saving_file)

    if save_table_to_file:
        if table_file is None:
            if table_folder is None:
                table_folder = os.getcwd()
            table_file = os.path.join(table_folder, table_filename)
        write_trigger_table(trigger_table=objects_table, file_path=table_file)

    if return_table:
        return objects_table


def build_kic_table_from_query_result(query_result_file, kic_retrieval_fields=Kic_retrieval_fields,
                                      save_table_to_file=True, table_file=None,
                                      table_filename='kic_query_table.ecsv', table_folder=None):
    if table_file is None:
        if table_folder is None:
            table_folder = os.getcwd()
        table_file = os.path.join(table_folder, table_filename)

    with open(query_result_file, 'r') as fil:
        lines = fil.readlines()

    headers = lines[0].split(',')
    units = lines[1].split(',')
    lines = lines[2:]
    lines = [line.split(',') for line in lines]
    for names in kic_retrieval_fields:
        name = names[1]

    objects_table = Table(masked=True)
    for i in range(len(kic_retrieval_fields)):
        name = kic_retrieval_fields[i][1]
        col = Column(data=np.empty(0, dtype='<U100' if name == 'target_id' else float),
                     name=name,
                     dtype='<U100' if name == 'target_id' else float,
                     description=headers[i],
                     unit=units[i],
                     format=None, meta=None, copy=False, copy_indices=True)
        objects_table.add_column(col)

    for line in lines:
        objects_table.add_row()
        for i in range(len(kic_retrieval_fields)):
            name = kic_retrieval_fields[i][1]
            val = line[i].strip()
            if val != '':
                if name == 'ra':
                    val = val.split(' ')
                    val = hms2deg(hh=float(val[0]), mm=float(val[1]), ss=float(val[2]))
                elif name == 'dec':
                    val = val.split(' ')
                    val = degamasec2deg(deg=float(val[0]), am=float(val[1]), asec=float(val[2]))
                elif name == 'target_id':
                    val = str(val).rjust(9, '0')
                else:
                    val = float(line[i].strip())
                objects_table[name][-1] = val

    if save_table_to_file:
        write_trigger_table(trigger_table=objects_table, file_path=table_file, overwrite=True)

    return objects_table


def apply_proper_motion(gaia_table, target_year=2010.0):
    """

    :param gaia_table:
    :type gaia_table: astropy.table
    :param target_year: year when we want the coordinates. For Kepler, it is 2010.0
    :type target_year: float
    :return:
    :rtype:
    """
    # Define epochs as Time objects
    gaia_epoch = Time(2016.0, format='jyear')  # Gaia DR3 reference epoch
    target_epoch = Time(target_year, format='jyear')  # Kepler reference epoch

    # Create SkyCoord object with proper motion
    gaia_coords = SkyCoord(ra=gaia_table['ra'].data[0] * u.deg,
                           dec=gaia_table['dec'].data[0] * u.deg,
                           pm_ra_cosdec=gaia_table['pmra'].data[0] * u.mas / u.yr,
                           pm_dec=gaia_table['pmdec'].data[0] * u.mas / u.yr,
                           frame='icrs',
                           distance=1.0 / (gaia_table['parallax'].data[0] * u.mas).to(u.arcsec),
                           obstime=gaia_epoch)

    # Propagate positions to Kepler epoch
    target_coords = gaia_coords.apply_space_motion(new_obstime=target_epoch)

    # Save new positions
    ra_target = target_coords.ra.deg
    dec_target = target_coords.dec.deg
    return ra_target, dec_target


def get_coordinates_with_proper_motion_for_target_id(target_id, gaia_trigger_table_file=locs.Gaia_kepler_file, target_year=2010.0):

    gaia_table_for_target_id = read_gaia_table_for_target_id(tid_list=[target_id],
                                                             file_path=gaia_trigger_table_file)
    ra_target, dec_target = apply_proper_motion(gaia_table=gaia_table_for_target_id, target_year=target_year)
    return ra_target, dec_target
