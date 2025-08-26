import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import h5py
from torch.utils.data.distributed import DistributedSampler
from accelerate import Accelerator

class MyDataset(Dataset):
    def __init__(self, ecg, ppg, abp):
        self.ecg = ecg
        self.ppg = ppg
        self.abp = abp
        
    def __len__(self):
        return len(self.abp)

    def __getitem__(self, idx):
        return self.ecg[idx], self.ppg[idx], self.abp[idx]
        
class DataPreparation:
    def __init__(self, train_data, valid_data, test_data, batch_size, num_workers=2):
        self.ecg_train, self.ppg_train, self.abp_train = self.aggregate_data(train_data)
        self.ecg_valid, self.ppg_valid, self.abp_valid = self.aggregate_data(valid_data)
        self.ecg_test, self.ppg_test, self.abp_test = self.aggregate_data(test_data)
        
        self.batch_size = batch_size
        self.num_workers = num_workers
        
    def aggregate_data(self, data):
        ecg_list = []
        ppg_list = []
        abp_list = []

        for file_data in data.values():
            ecg_list.append(file_data['ecg'].astype(np.float32))
            ppg_list.append(file_data['ppg'].astype(np.float32))
            abp_list.append(file_data['abp'].astype(np.float32))

        ecg = np.vstack(ecg_list)
        ppg = np.vstack(ppg_list)
        abp = np.vstack(abp_list)

        return ecg, ppg, abp

    def normalize_and_reshape(self, data, data_min, data_max):
        normalized_data = (data - data_min) / (data_max - data_min)
        return normalized_data.reshape(-1, 1, 1000)

    def segment_normalize_and_reshape(self, data):
        data_min = np.min(data)
        data_max = np.max(data)
        normalized_data = (data - data_min) / (data_max - data_min)
        return normalized_data.reshape(-1, 1, 1000)
    
    def preprocess_data(self):
        # Normalize and reshape ECG data
        ecg_min, ecg_max = -2, 4.5
        self.ecg_train = self.normalize_and_reshape(self.ecg_train, ecg_min, ecg_max)
        self.ecg_valid = self.normalize_and_reshape(self.ecg_valid, ecg_min, ecg_max)
        self.ecg_test = self.normalize_and_reshape(self.ecg_test, ecg_min, ecg_max)

        # Normalize and reshape PPG data
        self.ppg_train = self.segment_normalize_and_reshape(self.ppg_train)
        self.ppg_valid = self.segment_normalize_and_reshape(self.ppg_valid)
        self.ppg_test = self.segment_normalize_and_reshape(self.ppg_test)

        # Normalize and reshape ABP data
        abp_min, abp_max = 30, 220 
        self.abp_train = self.normalize_and_reshape(self.abp_train, abp_min, abp_max)
        self.abp_valid = self.normalize_and_reshape(self.abp_valid, abp_min, abp_max)
        self.abp_test = self.normalize_and_reshape(self.abp_test, abp_min, abp_max)
    
    def save_normalize_data(self, save_path):
        self.preprocess_data()
        with h5py.File(save_path, 'w') as f:
            f.create_dataset('ecg_train', data=self.ecg_train.astype(np.float32))
            f.create_dataset('ppg_train', data=self.ppg_train.astype(np.float32))
            f.create_dataset('abp_train', data=self.abp_train.astype(np.float32))

            f.create_dataset('ecg_valid', data=self.ecg_valid.astype(np.float32))
            f.create_dataset('ppg_valid', data=self.ppg_valid.astype(np.float32))
            f.create_dataset('abp_valid', data=self.abp_valid.astype(np.float32))

            f.create_dataset('ecg_test', data=self.ecg_test.astype(np.float32))
            f.create_dataset('ppg_test', data=self.ppg_test.astype(np.float32))
            f.create_dataset('abp_test', data = self.abp_test.astype(np.float32))
        
            
    def get_loaders(self):
        self.preprocess_data()
        print('normalizd finished')

        # Create standard loaders
        train_dataset = MyDataset(self.ecg_train, self.ppg_train, self.abp_train)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)
        print('train data loaded')

        val_dataset = MyDataset(self.ecg_valid, self.ppg_valid, self.abp_valid)
        self.val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)
        print('val data loaded')

        test_dataset = MyDataset(self.ecg_test, self.ppg_test, self.abp_test)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)
        print('test data loaded')

        return self.train_loader, self.val_loader, self.test_loader, len(self.ecg_train), len(self.ecg_valid), len(self.ecg_test)

    def ddp_get_loaders(self):
        self.preprocess_data()

        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()

        train_sampler = DistributedSampler(self.ecg_train, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(self.ecg_valid, num_replicas=world_size, rank=rank, shuffle=False)
        test_sampler = DistributedSampler(self.ecg_test, num_replicas=world_size, rank=rank, shuffle=False)

        train_dataset = MyDataset(self.ecg_train, self.ppg_train, self.abp_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, sampler=train_sampler, num_workers=self.num_workers, pin_memory=True)
        print('train data loaded')

        val_dataset = MyDataset(self.ecg_valid, self.ppg_valid, self.abp_valid)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, sampler=val_sampler, num_workers=self.num_workers, pin_memory=True)
        print('val data loaded')

        test_dataset = MyDataset(self.ecg_test, self.ppg_test, self.abp_test)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, sampler=test_sampler, num_workers=self.num_workers, pin_memory=True)
        print('test data loaded')


        return train_sampler, train_loader, val_loader, test_loader, len(self.ecg_train), len(self.ecg_valid), len(self.ecg_test)
