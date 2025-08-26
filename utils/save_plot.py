import matplotlib.pyplot as plt 
import numpy as np
import torch

def result_plot(save_name, random_idx_plot, raw_data, decoded_results, masked_start_index, wave_type):
    
    if wave_type == 'ecg':
        color = 'green'
    elif wave_type == 'ppg':
        color = 'blue'
    elif wave_type == 'abp':
        color = 'red'
    else:
        color = 'black'  
        
    raw_data = raw_data.cpu().detach().numpy()
    decoded_results = decoded_results.cpu().detach().numpy()
    # masked_start_index = masked_start_index.cpu().numpy()

    f, a = plt.subplots(5, 1, figsize=(8, 6))
    for plot_i, i in enumerate(random_idx_plot):
        target_points = masked_start_index[i]
        target_points = [point * 100 for point in target_points]

        a[plot_i].plot(raw_data[i][0], color=color, alpha=0.6, linestyle='dotted', label='true')
        a[plot_i].plot(decoded_results[i], color=color, label='pred')
        for point in target_points:
            a[plot_i].axvspan(point, point + 100, color='grey', alpha=0.3)
        a[plot_i].set_xticks(()); a[plot_i].set_yticks(()); a[2].set_ylabel(wave_type.upper())
    
    plt.tight_layout()
    plt.savefig(save_name, bbox_inches='tight')
