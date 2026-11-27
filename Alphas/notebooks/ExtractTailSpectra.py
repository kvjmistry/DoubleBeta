from invisible_cities.cities.components import deconv_pmt
from invisible_cities.core.core_functions import in_range
from invisible_cities.database  import load_db
import pandas as pd
import numpy as np
import tables as tb
import os
from scipy.signal import find_peaks
import sys
from scipy.interpolate import interp1d
from scipy.stats import trim_mean

# Sums the waveform
def sum_wf(wfs):
    element_wise_sum = np.zeros_like(wfs[0])

    # Sum the arrays element-wise
    for array in wfs:
        element_wise_sum += array

    return element_wise_sum

# Function to get peaks and their charge in a window
def get_charge_inWindow(times, wfs, noise, S2_sum_PMTs, thr_split, peak_minlen, peak_maxlen, pad, window, event, tc, label):
    """
    thr_split   : gaps of up to this many samples below threshold are merged (0 = strict)
    peak_minlen : minimum width in samples (inclusive)
    peak_maxlen : maximum width in samples, or None for no upper limit
    pad         : extra samples integrated either side of the threshold crossings
    """
    rows = []

    # Cut the waveform to the window of interest
    tsel_ = in_range(times, *window)
    wfs   = wfs[:, tsel_]
    nsamp = wfs.shape[1]

    for pmt_no, wf in enumerate(wfs):

        # Mark samples above threshold and find rising and falling edges
        above  = np.concatenate(([0], (wf > noise[pmt_no]).astype(int), [0]))
        edges  = np.diff(above)
        starts = np.flatnonzero(edges == 1)    # first sample above threshold
        ends   = np.flatnonzero(edges == -1)   # one past the last sample above threshold

        if len(starts) == 0:
            continue

        # Merge regions separated by gaps of thr_split samples or fewer
        gaps      = starts[1:] - ends[:-1]
        is_break  = gaps > thr_split
        starts    = starts[np.concatenate(([True], is_break))]
        ends      = ends[np.concatenate((is_break, [True]))]

        for s, e in zip(starts, ends):
            width_samples = e - s
            if width_samples < peak_minlen:
                continue
            if peak_maxlen is not None and width_samples > peak_maxlen:
                continue

            # Integrate the full pulse, extended by pad samples either side
            lo     = max(s - pad, 0)
            hi     = min(e + pad, nsamp)
            pe_int = wf[lo:hi].sum()

            # Middle of the pulse and its width in time
            # mid_idx   = (s + e - 1) / 2
            # peak_time = mid_idx * tc + window[0] # for mean peak time 
            peak_time = (np.argmax(wf[s:e]) + s)*tc + window[0]
            peak_wid  = width_samples * tc
            peak_height = wf[s:e].max()

            rows.append({
                "event": event,
                "pmt": pmt_no,
                "pe_int": pe_int,
                "peak_time": peak_time,
                "peak_width": peak_wid,
                "peak_height": peak_height,
                "win_start": window[0],
                "win_end": window[1],
                "noise_thr": noise[pmt_no],
                "S2_sum": S2_sum_PMTs[pmt_no],
                "label": label,
            })

    return pd.DataFrame(rows, columns=["event", "pmt", "pe_int", "peak_time", "peak_width", "peak_height", "win_start", "win_end", "noise_thr", "S2_sum", "label"])

def ADC_to_PE(wfs, datapmt):
    conv_factors = datapmt.adc_to_pes.to_numpy()

    for w in range(0, len(wfs)):
        if (conv_factors[w] == 1e5):
             wfs[w] = wfs[w]*0
        elif (conv_factors[w] == 0):
            wfs[w] = wfs[w]*0
        else:
            wfs[w] = wfs[w]/conv_factors[w]

    return wfs

# Get interpolation of the background noise just after the S2
def GetBaselineInterp(times, wfs):

    interps = []
    for pmt_no, wf in enumerate(wfs):

        # Apply trimmed mean over a sliding window
        window_size = 100  # Adjust as needed
        trim_ratio = 0.4  # Trim 40% from each side

        trimmed_wfm = np.array([
            trim_mean(wf[i:i+window_size], proportiontocut=trim_ratio) 
            for i in range(0, len(wf), window_size)
        ])

        # Downsample the time array to match the trimmed values
        trimmed_times = times[::window_size] + window_size*tc/2

        # Interpolate the smoothed data
        interp_func = interp1d(trimmed_times, trimmed_wfm, kind='cubic', bounds_error=False, fill_value=0)  # Cubic interpolation for smoothness
        interps.append(interp_func)

    return interps

# Uses the interpolation in a range to fix the baseline
def CorrectDeconvBaseline(t_pmt, tmin, tmax, interps, wfs):
    
    for pmt_no, wf in enumerate(wfs):
        # Apply the interpolation function to waveform time points
        amplitude_interpolated = interps[pmt_no](t_pmt)
        mask = (t_pmt < tmin) | (t_pmt > tmax)
        amplitude_interpolated[mask] = 0

        # Subtract the interpolated amplitude from the waveform amplitude
        wfs[pmt_no] = wf - amplitude_interpolated

    return wfs

# Function to get the mean and standard deviation of the baseline correction at grass lim start
def GetInterpParams(interps, window):
    interp_amp = np.array([])
    for interp in interps:
        interp_amp = np.append(interp_amp, interp(window[0]))

    mean_interp_amp=np.mean(interp_amp)
    std_interp_amp = np.std(interp_amp)

    return mean_interp_amp, std_interp_amp

# Function checks the start of the summed baseline
# if its all messed up then set fail flag for the event
def check_summed_baseline(wfs_sum):

    flag=True
    tc=25e-3
    
    # Check the baseline at the end and start match
    # otherwise there could be signal there so the baseline is all messed up
    num_samples = int(25/tc)
    baseline1=np.mean(wfs_sum[-num_samples:])
    baseline2=np.mean(wfs_sum[0:int(25/tc)])

    # Check if the baseline varies by more than 0.1 PE
    if (abs(baseline1 - baseline2) > 0.2):
        print("Error in baselines at start and end, flagging event")
        print(baseline1-baseline2)
        flag = False

    return flag

# Rebin a waveform
def rebin_array(arr, bin_size):
    new_len = len(arr) // bin_size  # Ensure integer division
    return np.mean(arr[:new_len * bin_size].reshape(new_len, bin_size), axis=1)

# Look a the summed waveform and look for S1/S2 peaks in the grass region. 
# Current function only searches for S1
def Check_for_Peaks_in_Grass(wfs_sum, window, S1_height, S2_rebin_height):

    flag=True
    tc=25e-3
    # Look in the window for large peaks that could be other S1/S2 pulses. 
    # This will mess up the reconstruction
    peaks, _ = find_peaks(wfs_sum[ int(window[0]/tc):int(window[1]/tc)], height=S1_height, distance=30/tc)

    # bin_fact=100 # rebin amount
    # wfs_sum_binned = rebin_array(wfs_sum, bin_fact)
    # peaks_rebin, _ = find_peaks(wfs_sum_binned[ int(window[0]/(tc*bin_fact)):int(window[1]/(tc*bin_fact))], height=S2_rebin_height)
    # peaks_rebin = peaks_rebin*bin_fact

    # peaks_filt = np.append(peaks, peaks_rebin)

    if (len(peaks) > 0):
        print(f"Found peaks in the grass region, flagging event, n S1 in grass = {len(peaks)}")
        print("S1:", peaks*tc + window[0])
        flag = False

    # if (len(peaks_rebin) > 0):
    #     print(f"Found peaks in the grass region, flagging event, n S2 in grass = {len(peaks_rebin)}")
    #     print("S2:", peaks_rebin*tc + window[0])
    #     flag = True # I am setting this to true to turn this off. Will rely on the IC to find S2s

    return flag

filename  = sys.argv[1]
RUN_NUMBER= int(sys.argv[2])
base_name = os.path.basename(filename)  # Extracts 'run_13852_0000_ldc1_trg0.waveforms.h5'
outfilename = base_name.replace(".waveforms", "_filtered")

# Turn off auto masking in deconv function
# It messes with the PMT indexing in this script
mask   = False

# Default parameters
thr_split       = 1                # Maximum number of samples allowed to be below threshold to consider it a peak
peak_minlen     = 2                # Minimum number of samples above threshold in a peak
peak_maxlen     = 20               # Maximum number of samples above threshold in a peak
tc              = 25e-3            # Constant to convert from samples to time or vice versa. 
noise_sigma     = 4                # How many STD above noise for the single PEs to be

noise_lim       = list([0, 90])    # Time window to calculate the noise baseline
cath_lim        = 2600, 2600       # Start/end window for cathode events
trig_time       = 1600             # Expected time of the S2
S1_lim          = list([0, 100])   # The search window for single PEs for S1 incl the S1
S1_height       = 4                # Height to search for S1s
S1_window       = 100, 1585        # Window to search for S1
S2_rebin_height = 0.6              # For a rebinned waveform, check for small S2 signals with this amplitude
S2_window       = 1585, 1800       # Window to search for S2
S2_height       = 8                # Height to search for S2s
buffer_len      = 2600             # The length of the buffer window
S2_lim          = 1650, buffer_len # S2 time window search
S1_pad          = 0.25             # Time to search for PEs just before the S1
S1_only         = False            # Flag to check if we are running over an S1 only event or not
S2_win          = 1570, 1630       # The window to integrate the S2 pulse from

dead_pmts = []

# LPR Argon Nominal, short buffer
if (RUN_NUMBER == 13850 or RUN_NUMBER == 13852 or RUN_NUMBER == 14180):
    buffer_len  = 2000
    S2_lim      = 1050, buffer_len
    S1_height   = 10
    S1_window   = 100, 985
    S2_window   = 985, 1200
    cath_lim    = 1785, 1860 
    trig_time   = 1000
    S2_win      = 970, 1030
    dead_pmts   = [3, 16, 24, 36, 37, 38, 39,40, 41, 48, 53, 58]

# LPR Argon no circulation
elif (RUN_NUMBER == 13859):
    buffer_len  = 2000
    # option for grass lim in case we run out of memory for no circ run
    # S2_lim      = 1300, buffer_len 
    
    # Use default argon params
    S2_lim      = 1050, buffer_len 

    S1_window   = 100, 985
    cath_lim    = 1785, 1860 
    trig_time   = 1000
    S2_win      = 970, 1030
    dead_pmts   = [3, 16, 24, 36, 37, 38, 39,40, 41, 48, 53, 58]

# LPR Xe nominal (14498) and LPR Xe hot getter (14780)
elif (RUN_NUMBER == 14498 or RUN_NUMBER == 14780):
    dead_pmts = [3, 16, 24, 36, 37, 38, 39,40, 41, 48, 53, 58]

# HPR Xe nominal and other conditions with same buffer sizes
elif (RUN_NUMBER == 16156 or RUN_NUMBER == 16168 or RUN_NUMBER == 16169 or RUN_NUMBER == 16170 or RUN_NUMBER == 16171): 
    dead_pmts = [39, 36, 42, 46] 

# HPR Xe longer buffer
elif (RUN_NUMBER == 16167): 
    buffer_len  = 3200
    cath_lim    = 3050, buffer_len # The cathode peak should be basically right to the end of the buffer
    dead_pmts   = [39, 36, 42, 46] 

# HPR Xe S1 run
elif (RUN_NUMBER == 16173 or RUN_NUMBER == 16174): 
    S1_window   = 0, 2600
    S1_only     = True
    S1_lim      = list([0, buffer_len])
    dead_pmts   = [39, 36, 42, 46] 

else:
    raise Exception("Could not find init params for the run. Please check the inputs") 

if (S1_only):
    print("Running params for S2 only run!!")


# Deconvolution function
deconv = deconv_pmt("next100", RUN_NUMBER, 62400, mask=mask)

# Load in the database for SiPMs
detector_db = "next100"
datasipm = load_db.DataSiPM(detector_db, RUN_NUMBER)
datapmt  = load_db.DataPMT(detector_db,  RUN_NUMBER)

data = []

# Loop over the events
with tb.open_file(filename) as file:
    evt_info = file.root.Run.events
    rwf      = file.root.RD.pmtrwf

    for evt_no, wfs in enumerate(rwf):

        evt_id = evt_info[evt_no][0]
        print("On event: ", evt_no, " (", evt_id, ")")

        _, ts = evt_info[evt_no]

        # ######## ADD EVENT FILTER CHECK HERE
        # good_events = [  2,  58,  65,  86, 100, 121, 177, 184, 240, 254, 310, 359, 366, 373, 408, 415, 513, 548, 569, 583, 597]
        # if (evt_id not in good_events):
        #     continue

        # Deconvolve the PMT signal
        wfs = deconv(wfs)

        # Convert the ADC to PE
        wfs = ADC_to_PE(wfs, datapmt)

        # Zero out the dead PMTs
        for pmt_ in dead_pmts:
            wfs[pmt_] = np.arange(wfs[pmt_] .size) * 0
        
        # The time binning
        times   = np.arange(wfs[0].size) * tc # sampling period is in mus

        # Summed waveform
        wfs_sum = sum_wf(wfs)

        # Search window for the S1
        ####!!! We should probably use the IC reconstructed S1 position here...
        S1, _ = find_peaks(wfs_sum[ int(S1_window[0]/tc):int(S1_window[1]/tc)], height=S1_height, distance=10/tc)
        S1 = S1 + int(S1_window[0]/tc)

        if (not S1_only):
            S2, _ = find_peaks(wfs_sum[ int(S2_window[0]/tc):int(S2_window[1]/tc)], height=S2_height, distance=50/tc)
            S2 = S2 + int(S2_window[0]/tc)

        if (len(S1) != 1):
            print("No S1 or too many S1s!")
            continue

        if (S1[0]*tc < 100):
            print("S1 too early, dropping event")
            continue

        if (not S1_only):
            if (len(S2) != 1):
                print("No S2 or too many S2s!")
                continue

        # Search window for single PEs after the S1 peak
        S1_lim[0] = S1[0]*tc - S1_pad # Search for PEs 250ns before S1

        if (not S1_only):
            S1_lim[1] = S2[0]*tc - 30     # Search up to 30 mus before S2

        # Calculate the noise of the PMT within the window
        # Use an adjustable window based on where the S1 is
        noise = []
        noise_lim[1] = S1[0]*tc - 5
        for pmt_no, wf in enumerate(wfs):
            noise.append(noise_sigma*np.std(wf[int(noise_lim[0]/tc):int(noise_lim[1]/tc)]))

        # Make array of -1s for S2 areas by PMT
        S2_sum_PMTs = np.full(len(wfs), -1) 

        if (not S1_only):

            # Get the S2 sum for each PMT
            S2_sum_PMTs = []
            for pmt_no, wf in enumerate(wfs):
                S2_sum_PMTs.append(wf[int(S2_win[0]/tc):int(S2_win[1]/tc)].sum())

            # Interpolation of the baseline
            interps = GetBaselineInterp(times, wfs)
            mean_interp_amp, std_interp_amp = GetInterpParams(interps, S2_lim)

            # Correct the waveforms
            wfs = CorrectDeconvBaseline(times, S2_lim[0], buffer_len, interps, wfs) # Correct baseline to the end of the waveform
            
            # corrected summed waveform
            wfs_sum_cor = sum_wf(wfs)

            # Search in the grass windows
            # Check the baseline, if we got something really negative
            # then the deconvolution likely failed, so skip grass calculation
            min_baseline = min(wfs_sum_cor[int((S2_lim[0]-50)/tc):int((S2_lim[0]+100)/tc)])
            if (min_baseline < -5):
                pass_flag_deconv = False
                print("Problem with deconvolution, flagging event", min_baseline)
            else:
                pass_flag_deconv = True

        event_df_list = []
        S1_df      = get_charge_inWindow(times, wfs, noise, S2_sum_PMTs, thr_split, peak_minlen, peak_maxlen, 2, S1_lim,    evt_id, tc, "S1")
        
        if (not S1_only):
            S2_grass   = get_charge_inWindow(times, wfs, noise, S2_sum_PMTs, thr_split, peak_minlen, peak_maxlen, 2, S2_lim,    evt_id, tc, "S2_tail")
            noise_df   = get_charge_inWindow(times, wfs, noise, S2_sum_PMTs, thr_split, peak_minlen, peak_maxlen, 2, noise_lim, evt_id, tc, "noise")
            cathode_df = get_charge_inWindow(times, wfs, noise, S2_sum_PMTs, thr_split, peak_minlen, peak_maxlen, 2, cath_lim,  evt_id, tc, "cathode")
        
            # Correct the peak times
            time_cols = ["peak_time"]

            windows = {
                "S1":        (S1_df,      S1_lim[0] + S1_pad),
                "S2_tail":   (S2_grass,   S2_lim[0]),
                "noise":     (noise_df,   noise_lim[0]),
                "cathode":   (cathode_df, cath_lim[0]),
            }

            for df, start in windows.values():
                df[time_cols] = df[time_cols] - start

        # If only S1, just need to correct the S1 df
        else:
            S1_df["peak_time"] = S1_df["peak_time"] - S1_lim[0] + S1_pad

        # Combine to the dataframe
        if (not S1_only):
            event_df_list.append(S1_df)
            event_df_list.append(S2_grass)
            event_df_list.append(noise_df)
            event_df_list.append(cathode_df)
        else:
            event_df_list.append(S1_df)
            
        # Merge all the dataframes together
        event_df_list_merge = pd.concat([d for d in event_df_list if len(d)], ignore_index=True)

        # Check for extra S1/S2 peaks in S1 region
        S1_lim_rej = S1_lim.copy()
        S1_lim_rej[0] = S1_lim[0] + 10
        pass_flag_S1_grass = Check_for_Peaks_in_Grass(wfs_sum, S1_lim_rej, S1_height, S2_rebin_height)

        # Check for extra S1/S2 peaks in noise region
        pass_flag_noise = Check_for_Peaks_in_Grass(wfs_sum, noise_lim, S1_height, S2_rebin_height)

        if (not S1_only):
            # Check for extra S1/S2 peaks in S2 region
            pass_flag_S2_grass = Check_for_Peaks_in_Grass(wfs_sum, S2_lim, S1_height, S2_rebin_height)
            
            # Check the start of the wfs sum for really neg start
            # This happens of there was an event just before the waveform start I think
            pass_flag_baseline = check_summed_baseline(wfs_sum)

        # Skip some checks if we have S1 only run or all 
        if (not S1_only):
            event_df_list_merge["pass_deconv"]   = pass_flag_deconv
            event_df_list_merge["pass_base"]     = pass_flag_baseline
            event_df_list_merge["pass_S1_grass"] = pass_flag_S1_grass
            event_df_list_merge["pass_S2_grass"] = pass_flag_S2_grass
            event_df_list_merge["pass_noise"]    = pass_flag_noise
        else:
            # Set any global fail flags
            event_df_list_merge["pass_deconv"]   = True
            event_df_list_merge["pass_base"]     = True
            event_df_list_merge["pass_S1_grass"] = pass_flag_S1_grass
            event_df_list_merge["pass_S2_grass"] = True
            event_df_list_merge["pass_noise"]    = pass_flag_noise

        data.append(event_df_list_merge)

    # Merge everything
    data     = pd.concat([d for d in data if len(d)], ignore_index=True)

print(data)
print(f"Number of saved events: {len(data.event.unique())}")
print(f"Saved events: {data.event.unique()}")

outdir = f"/media/argon/HDD_8tb/Krishan/NEXT100Data/alpha/filtered/{RUN_NUMBER}/"
os.makedirs(outdir, exist_ok=True)


with pd.HDFStore(outdir + outfilename, mode='w', complevel=5, complib='zlib') as store:
    # Write each DataFrame to the file with a unique key
    store.put('data', data, format='table')
