import yaml 
import h5py
import numpy as np 
from Trainer.OOOPHY_M_Trainer import Trainer
from models.OOOPHY_M import OOOPHY_model
import torch 
from torch.utils.data import DataLoader
from utils.models import OOOPHY_M_Dataset
import os 
from utils.set_device import seed_everything

if __name__ == "__main__":

    config_path = './configs/pretrain/OOOPHY_M.yaml'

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

    odir = f'./result/OOOPHY_M_{BATCH_SIZE}_{lr}/' 
    if not os.path.exists(odir):
        os.makedirs(odir)
        
    with h5py.File(prtraing_multi_mae_data_path, 'r') as f:
        ecg_train = np.array(f['ecg_train'])
        ppg_train = np.array(f['ppg_train'])
        abp_train = np.array(f['abp_train'])

        ecg_valid = np.array(f['ecg_valid'])
        ppg_valid = np.array(f['ppg_valid'])
        abp_valid = np.array(f['abp_valid'])
    
    print(np.std(ecg_train))
    print(np.std(ppg_train))
    print(np.std(abp_train))

    model = OOOPHY_model(seq_len=1000, patch_size=patch_size, in_chans=1, embed_dim=emb_dim, depth = emb_depth, decoder_embed_dim = decoder_dim, decoder_depth=decoder_depth)

    print('Valid...')
    val_dataset = OOOPHY_M_Dataset(torch.tensor(ecg_valid, dtype=torch.float32), torch.tensor(ppg_valid, dtype=torch.float32), torch.tensor(abp_valid, dtype=torch.float32))
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True) 
    val_cnt = len(ecg_valid)

    print('Train...')
    train_dataset = OOOPHY_M_Dataset(torch.tensor(ecg_train, dtype=torch.float32), torch.tensor(ppg_train, dtype=torch.float32), torch.tensor(abp_train, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True) 
    train_cnt = len(ecg_train)        
                            
    trainer = Trainer(model, train_loader, val_loader, config_path, odir)
    trainer.train()
