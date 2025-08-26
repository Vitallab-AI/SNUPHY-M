import yaml 
import h5py
import numpy as np 
from Trainer.single_ssl_Trainer import Trainer
from models.single_ssl import SingleSSL_model
import torch 
from torch.utils.data import DataLoader
import random 
import torch.nn as nn
from utils.models import SingleDataset
import os 
from utils.set_device import seed_everything

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print('number of gpu:', str(torch.cuda.is_available()))
    print(torch.cuda.device_count())

    config_path = './configs/pretrain/SNUPHY_M.yaml'

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        prtraing_multi_mae_data_path = config['prtraing_multi_mae_data_path']
        patch_size = config['patch_size']
        BATCH_SIZE = config['batch_size']
        lr = config['learning_rate']
        emb_dim = config['emb_dim']
        emb_depth =config['emb_depth']
        decoder_dim = config['decoder_dim']
        decoder_depth = config['decoder_depth']
        seed = config['random_seed']
        
    seed_everything(seed)

    odir = f'./result/SNUPHY_M_{BATCH_SIZE}_{lr}/' 
    if not os.path.exists(odir):
        os.makedirs(odir)

    with h5py.File(prtraing_multi_mae_data_path, 'r') as f:
        # 데이터셋 로드
        ecg_train = np.array(f['ecg_train'])
        ppg_train = np.array(f['ppg_train'])
        abp_train = np.array(f['abp_train'])

        ecg_valid = np.array(f['ecg_valid'])
        ppg_valid = np.array(f['ppg_valid'])
        abp_valid = np.array(f['abp_valid'])
    
    for signal_type in ['ecg', 'ppg', 'abp']:
        
        if signal_type == 'ecg':
            with h5py.File(prtraing_multi_mae_data_path, 'r') as f:
                train = np.array(f['ecg_train'])
                valid = np.array(f['ecg_valid'])
                
        elif signal_type == 'ppg':
            with h5py.File(prtraing_multi_mae_data_path, 'r') as f:
                train = np.array(f['ppg_train'])
                valid = np.array(f['ppg_valid'])
                
        else:
            with h5py.File(prtraing_multi_mae_data_path, 'r') as f:
                train = np.array(f['abp_train'])
                valid = np.array(f['abp_valid'])
                
        model = SingleSSL_model(seq_len=1000, patch_size=patch_size, in_chans=1, embed_dim=emb_dim, depth = emb_depth, decoder_embed_dim = decoder_dim, decoder_depth=decoder_depth)

        print('Valid...')
        val_dataset = SingleDataset(torch.tensor(valid, dtype=torch.float32))
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True) 
        val_cnt = len(valid)

        print('Train...')
        train_dataset = SingleDataset(torch.tensor(train, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True) 
        train_cnt = len(train)

        trainer = Trainer(model, train_loader, val_loader, config_path, odir)
        trainer.train()
