import torch
import random

from torch.utils.data import Dataset

class SingleDataset(Dataset):
    def __init__(self, signal):
        self.signal = signal
        
    def __len__(self):
        return len(self.signal)
    
    def __getitem__(self, idx):
        signal = self.signal[idx]        
        return signal

class OOOPHY_M_Dataset(Dataset):
    def __init__(self, ecg, ppg, abp):
        self.ecg = ecg
        self.ppg = ppg
        self.abp = abp
        
    def __len__(self):
        return len(self.abp)
    
    def __getitem__(self, idx):
        ecg = self.ecg[idx]
        ppg = self.ppg[idx]
        abp = self.abp[idx]
        return ecg, ppg, abp
    
class DownstreamDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y
        
    def __len__(self):
        return len(self.x)  
    
    def __getitem__(self, idx):
        x = self.x[idx]
        y = self.y[idx]
        return x, y
    
def masked_token(data, mask_token):
    data_mask = data.clone() 
    data_mask[mask_token != 0] = float('nan')  
    
    not_nan = torch.isfinite(data_mask) 
    data_mask = data_mask[not_nan]
    return data_mask

def get_unique_random_numbers(masking_cnt):
    numbers = random.sample(range(0, 20), masking_cnt)  
    return numbers
