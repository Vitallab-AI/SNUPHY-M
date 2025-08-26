import torch
import os 
import csv
def smape_loss(y_pred, y_true):
    denominator = (torch.abs(y_true) + torch.abs(y_pred)) / 2
    diff = torch.abs(y_pred - y_true)
    smape = torch.mean(diff / denominator)  # 기존의 SMAPE 계산
    normalized_smape = smape * 2  # 표준화된 SMAPE
    return normalized_smape

def pearson_correlation_loss(y_pred, y_true):
    x_bar = torch.mean(y_pred)
    y_bar = torch.mean(y_true)

    covariance = torch.mean((y_pred - x_bar) * (y_true - y_bar))

    std_x = torch.sqrt(torch.mean((y_pred - x_bar) ** 2))
    std_y = torch.sqrt(torch.mean((y_true - y_bar) ** 2))

    # Pearson correlation coefficient 계산
    pearson_corr = covariance / (std_x * std_y + 1e-8)  # 0으로 나누는 것을 방지

    return 1 - pearson_corr


def init_csv_file(result_csv_path):
    if not os.path.exists(result_csv_path):
        with open(result_csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Epoch', 'Train Loss', 'Val Loss'])
         
def append_loss_to_csv(result_csv_path, epoch, train_loss, val_loss):
    with open(result_csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([epoch, train_loss, val_loss])

def fn_loss(ecg, ecg_decoded, ppg, ppg_decoded, abp, abp_decoded, 
            criterion_ecg, criterion_ppg, criterion_abp):
    
    rmse_ecg = torch.sqrt(criterion_ecg(ecg_decoded, ecg.view(ecg.shape[0], -1)))
    rmse_ppg = torch.sqrt(criterion_ppg(ppg_decoded, ppg.view(ppg.shape[0], -1)))
    rmse_abp = torch.sqrt(criterion_abp(abp_decoded, abp.view(abp.shape[0], -1)))

    corr_ecg = pearson_correlation_loss(ecg_decoded, ecg.view(ecg.shape[0], -1))
    corr_ppg = pearson_correlation_loss(ppg_decoded, ppg.view(ppg.shape[0], -1))
    corr_abp = pearson_correlation_loss(abp_decoded, abp.view(abp.shape[0], -1))
        
    ecg_loss = (0.8 * rmse_ecg) + (0.2 * corr_ecg) # + (0.005 * lmax_ecg)  # lmax_ecg is commented out
    ppg_loss = (0.8 * rmse_ppg) + (0.2 * corr_ppg)
    abp_loss = (0.8 * rmse_abp) + (0.2 * corr_abp) # + (0.005 * lmax_abp)  # lmax_abp is commented out
    
    total_loss = ecg_loss + ppg_loss + abp_loss
    
    return total_loss, rmse_ecg, corr_ecg, rmse_ppg, corr_ppg, rmse_abp, corr_abp, ecg_loss, ppg_loss, abp_loss 


def single_ssl_fn_loss(signal, signal_decoded, criterion_single):
    
    rmse_signal = torch.sqrt(criterion_single(signal_decoded, signal.view(signal.shape[0], -1)))
    corr_signal = pearson_correlation_loss(signal_decoded, signal.view(signal.shape[0], -1))
   
    signal_loss = (0.8 * rmse_signal) + (0.2 * corr_signal) # + (0.005 * lmax_ecg)  # lmax_ecg is commented out
    total_loss = signal_loss
    
    return total_loss
