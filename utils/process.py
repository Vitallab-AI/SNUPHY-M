import numpy as np
import pandas as pd
import neurokit2 as nk
import utils.pyvital_utils as pv 
import scipy.signal as sig
from scipy.signal import cheby2, sosfiltfilt
import math
import pyvital_utils as arr
import matplotlib.pyplot as plt

def process_beat(seg, SRATE, type_, origin_seg = None):

    try:
        maxlist = nk.ppg_peaks(seg, sampling_rate=SRATE, show=False) # max peak detect
        maxlist = maxlist[0][maxlist[0]['PPG_Peaks']  == 1].index
        
        minlist = nk.ppg_peaks(-seg+100, sampling_rate=SRATE, show=False) # min peak detect 
        minlist = minlist[0][minlist[0]['PPG_Peaks']  == 1].index
        
    except:
        return 0, [], [], []

    if (minlist is None) and (maxlist is None):
        return 0, [], maxlist, minlist
    
    if len(maxlist) - len(minlist) > 1:
        return 0, [], maxlist, minlist

    if type_ == 'abp':
        seg = origin_seg
        
    # beat lengths
    beatlens = []
    beats = []
    beats_128 = []
    for i in range(1, len(maxlist) - 1):
        beatlen = maxlist[i] - maxlist[i - 1]  # in samps
        pp_left = abs(seg[maxlist[i-1]] - seg[minlist[i]])
        pp_right = abs(seg[maxlist[i+1]] - seg[minlist[i]])
        
        if not 20 < pp_left < 100:
            return 0, [], maxlist, minlist
        
        elif not 20 < pp_right < 100:
            return 0, [], maxlist, minlist

        elif beatlen < 30:  # print('{} too fast rhythm {}'.format(id, beatlen))
            return 0, [], maxlist, minlist
        
        elif beatlen > 300 or (i == 1 and maxlist[0] > 300) or (i == len(maxlist) - 1 and len(seg) - maxlist[i] > 300):
            return 0, [], maxlist, minlist
        else:
            beatlens.append(beatlen)
            beat = seg[minlist[i - 1]: minlist[i]]
            beats.append(beat)
            resampled = sig.resample(beat, 128)
            beats_128.append(resampled)

    if not beats_128:
        return 0, [], maxlist, minlist

    avgbeat = np.array(beats_128).mean(axis=0)

    nucase_mbeats = len(beats)
    if (nucase_mbeats < 5) & (nucase_mbeats > 30):  # print('{} too small # of rhythm {}'.format(id, nucase_mbeats))
        return 0, [], maxlist, minlist
    else:
        meanlen = np.mean(beatlens)
        stdlen = np.std(beatlens)
        if stdlen > meanlen * 0.2:  # print('{} irregular thythm', format(id))
            return 0, [], maxlist, minlist

    beatstds = []
    for i in range(len(beats_128)):
        if np.corrcoef(avgbeat, beats_128[i])[0, 1] > 0.9:
            beatstds.append(np.std(beats[i]))
            
    if len(beatstds) != len(beats_128):
        return 0, [], maxlist, minlist
    else:
        return np.mean(beatstds), avgbeat, maxlist, minlist

def ecg_processing(ecg_signal, SRATE):

    try:
        ecg_peaks = nk.ecg_findpeaks(ecg_signal, sampling_rate = SRATE)
        ecg_peaks = ecg_peaks['ECG_R_Peaks']
        
        _, waves_peak = nk.ecg_delineate(ecg_signal, ecg_peaks, sampling_rate=SRATE, method="dwt", show=False)  #  D3_180719_113348: rpeak 가 너무 솟아있음 
    except:
        return 0, []
    
    ECG_ponset = waves_peak['ECG_P_Onsets']
    ECG_ponset = [x for x in ECG_ponset if not math.isnan(x)]

    # ECG_Toffset = waves_peak['ECG_T_Offsets']
    # print(ECG_ponset)
    # filtered_list = [x for x in my_list if not math.isnan(x)]
    
    beats = []
    beats_128 = []
    for i in range(1, len(ECG_ponset) - 1):
        beat = ecg_signal[ECG_ponset[i - 1]: ECG_ponset[i]]
        beats.append(beat)
        try:
            resampled = sig.resample(beat, 128)
            beats_128.append(resampled)
        except:
            return 0, []
        
    rr_interval_sd = np.std(np.diff(ecg_peaks))
    
    if (len(ecg_peaks) < 5)|(len(ecg_peaks) > 30): 
        '''
        plt.figure(figsize=(20,5))
        plt.plot(ecg_signal)
        plt.scatter(ECG_ponset, ecg_signal[ECG_ponset], c='g')
        plt.scatter(ecg_peaks, ecg_signal[ecg_peaks], c='r')
        plt.savefig('/home/seonga/ECG_FD/ecg_plot/ecg_peaks_{}_{}.png'.format(caseid, idx), bbox_inches='tight')
        '''
        return 0, ecg_peaks

    elif (len(ECG_ponset) < 5)|(len(ECG_ponset) > 30):
        '''
        plt.figure(figsize=(20,5))
        plt.plot(ecg_signal)
        plt.scatter(ECG_ponset, ecg_signal[ECG_ponset], c='g')
        plt.scatter(ecg_peaks, ecg_signal[ecg_peaks], c='r')
        plt.savefig('/home/seonga/ECG_FD/ecg_plot/ecg_ponset_{}_{}.png'.format(caseid, idx), bbox_inches='tight')
        '''
        return 0, ecg_peaks
    
    elif rr_interval_sd > 30:
        '''
        plt.figure(figsize=(20,5))
        plt.plot(ecg_signal)
        plt.scatter(ECG_ponset, ecg_signal[ECG_ponset], c='g')
        plt.scatter(ecg_peaks, ecg_signal[ecg_peaks], c='r')
        plt.title(f'rr_interval_sd: {round(rr_interval_sd, 2)}')
        plt.savefig('/home/seonga/ECG_FD/ecg_plot/rr_interval_sd_{}_{}.png'.format(caseid, idx), bbox_inches='tight')
        '''
        return 0, ecg_peaks  
    
    if len(beats_128) <= 3:
        return 0, ecg_peaks
    
    avgbeat = np.array(beats_128).mean(axis=0)
    beatstds = []
    for i in range(len(beats_128)):
        if np.corrcoef(avgbeat, beats_128[i])[0, 1] > 0.9:
            beatstds.append(np.std(beats[i]))
            
    if len(beatstds) != len(beats):
        return 0, ecg_peaks
    else:
        return np.mean(beatstds), ecg_peaks

def find_continuous_zeros(input_sig):
    # input_sig의 연속적인 요소 간의 차이를 계산
    diff = np.diff(input_sig)

    # 거의 0에 가까운 차이를 가진 위치 찾기
    near_zero_diff = np.where(np.abs(diff) < 1e-10)[0]

    # 연속적으로 3번 이상 0에 가까운 차이가 있는 위치 찾기
    count = 0
    zero_indices = []
    for i in range(len(near_zero_diff) - 1):
        if near_zero_diff[i] + 1 == near_zero_diff[i + 1]:
            count += 1
            if count >= 2:  # 이미 2번 연속 발견했으므로 3번째 발견시 추가
                zero_indices.append(near_zero_diff[i - 1])
        else:
            count = 0
    return zero_indices

def cheby_bandpass_filter_ppg(signal, fs):
    # Define the frequency band edges in Hz
    f_low = 0.5  # high-pass cut-off
    f_high = 12  # low-pass cut-off
    
    # Design the fourth-order Chebyshev Type II bandpass filter
    sos = cheby2(4, 40, [f_low, f_high], btype='bandpass', fs=fs, output='sos')
    
    # Use sosfiltfilt to apply the filter to the signal to avoid phase shifting
    filtered_signal = sosfiltfilt(sos, signal, axis=0)
    
    return filtered_signal

def moving_average_filter(signal, fs, duration_ms=10):
    # Convert the duration from milliseconds to number of samples
    n_samples = int(fs * (duration_ms / 1000.0))
    
    # Create the moving average filter (boxcar window)
    window = np.ones(n_samples) / n_samples
    
    # Apply the filter to the signal
    filtered_signal = np.convolve(signal, window, mode='same')
    
    return filtered_signal

def calculate_heart_rate(rr_interval):
    return 60 / rr_interval

def estimate_r_peak_count(total_duration, peak_index):
    if len(peak_index) == 0:
        return 0

    average_rr_interval = np.mean(np.diff(peak_index)) / 100
    estimated_r_peak_count = total_duration / average_rr_interval
    return estimated_r_peak_count

def is_abnormal_signal(peak_index, total_duration = 10):
    estimated_r_peak_count = estimate_r_peak_count(total_duration, peak_index)
    
    if np.abs(len(peak_index) - estimated_r_peak_count) <= 2:
        return False 
    else:
        return True