import yaml 
import numpy as np 
import h5py 
import os
from models.OOOPHY_M import OOOPHY_model
from models.single_ssl import SingleSSL_model
import torch
from utils.models import OOOPHY_M_Dataset, SingleDataset, DownstreamDataset
from Trainer.downstream_Trainer import RegressionModel, ClassificationModel, Trainer, evaluate_model_reg, evaluate_model_cls, all_mae_inference, single_inference
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd 

class DataProcessor:
    def __init__(self, config_path='./configs/downstream/linear_probing/linear_probing.yaml'):
        self.config = self.load_config(config_path)
    
    def load_config(self, config_path):
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    
    def load_data(self, data_path):
        with h5py.File(data_path, 'r') as f:
            data = {
                'ecg_train': np.array(f['ecg_train']),
                'ppg_train': np.array(f['ppg_train']),
                'abp_train': np.array(f['abp_train']),
                'y_train': np.array(f['y_train']),
                'c_train': np.array(f['c_train']),
                
                'ecg_valid': np.array(f['ecg_valid']),
                'ppg_valid': np.array(f['ppg_valid']),
                'abp_valid': np.array(f['abp_valid']),
                'y_valid': np.array(f['y_valid']),
                'c_valid': np.array(f['c_valid']),
                
                'ecg_test': np.array(f['ecg_test']),
                'ppg_test': np.array(f['ppg_test']),
                'abp_test': np.array(f['abp_test']),
                'y_test': np.array(f['y_test']),
                'c_test': np.array(f['c_test'])
            }
        return data
    
    def subset_data_by_ratio(self, data, ratio, target):
        if target in ['bmi_reg_no_filter', 'age_reg_no_filter']:
            c_train = data['c_train']
            c_valid = data['c_valid']

            unique_ctrain = np.unique(c_train)
            target_size = int(unique_ctrain.shape[0] * ratio)
            indices = np.random.choice(unique_ctrain.shape[0], int(target_size), replace=False)
            target_ctrain = unique_ctrain[indices]
            train_indices = np.isin(c_train, target_ctrain)

            data['ecg_train'] = data['ecg_train'][train_indices]
            data['ppg_train'] = data['ppg_train'][train_indices]
            data['abp_train'] = data['abp_train'][train_indices]
            data['y_train'] = data['y_train'][train_indices]

            unique_c_valid = np.unique(c_valid)
            target_size = int(unique_c_valid.shape[0] * ratio)
            indices = np.random.choice(unique_c_valid.shape[0], int(target_size), replace=False)
            target_cvalid = unique_c_valid[indices]
            valid_indices = np.isin(c_valid, target_cvalid)

            data['ecg_valid'] = data['ecg_valid'][valid_indices]
            data['ppg_valid'] = data['ppg_valid'][valid_indices]
            data['abp_valid'] = data['abp_valid'][valid_indices]
            data['y_valid'] = data['y_valid'][valid_indices]

        else:
            target_size = int(data['ecg_train'].shape[0] * ratio)
            train_indices = np.random.choice(data['ecg_train'].shape[0], int(target_size), replace=False)
            data['ecg_train'] = data['ecg_train'][train_indices]
            data['ppg_train'] = data['ppg_train'][train_indices]
            data['abp_train'] = data['abp_train'][train_indices]
            data['y_train'] = data['y_train'][train_indices]

            target_size = int(data['ecg_valid'].shape[0] * ratio)
            valid_indices = np.random.choice(data['ecg_valid'].shape[0], int(target_size), replace=False)
            data['ecg_valid'] = data['ecg_valid'][valid_indices]
            data['ppg_valid'] = data['ppg_valid'][valid_indices]
            data['abp_valid'] = data['abp_valid'][valid_indices]
            data['y_valid'] = data['y_valid'][valid_indices]

        return data

    def select_target_columns(self, y_train, y_valid, y_test, target):
        if target in ['age_reg', 'age_reg_no_filter']:
            y_train = y_train[:, 0]
            y_valid = y_valid[:, 0]
            y_test = y_test[:, 0]

        elif target == 'sex_cls':
            y_train = y_train[:, 1]
            y_valid = y_valid[:, 1]
            y_test = y_test[:, 1]

        elif target in ['bmi_reg', 'bmi_reg_no_filter']:
            y_train = y_train[:, 4]
            y_valid = y_valid[:, 4]
            y_test = y_test[:, 4]

        y_train = y_train.reshape(-1, 1)
        y_valid = y_valid.reshape(-1, 1)
        y_test = y_test.reshape(-1, 1)
        
        return y_train, y_valid, y_test
    
    def prepare_dataset(self, target_config, ratio):
        data = self.load_data(target_config['data_path'])
        data = self.subset_data_by_ratio(data, ratio, target_config['name'])
        return data
    
class ExperimentRunner:
    def __init__(self, data, base_dir, signal_type, target, lr, optimizer_type, model_type, masking_type, BATCH_SIZE_FOR_DS):
        self.data = data
        self.base_dir = base_dir
        self.signal_type = signal_type
        self.model_type = model_type
        self.target = target
        self.lr = lr
        self.optimizer_type = optimizer_type
        self.BATCH_SIZE_FOR_DS = BATCH_SIZE_FOR_DS
        self.masking_type = masking_type
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        self.odir = self.initialize_output_directory()
        self.encoder_layer, self.decoder_layer = self.parse_layers_from_filename()
    
    def initialize_output_directory(self):
        odir = self.base_dir
        downstream_task_dir = os.path.join(self.base_dir, 'downstream_task')
        if not os.path.exists(downstream_task_dir):
            os.makedirs(downstream_task_dir)
        return odir
    
    def parse_layers_from_filename(self):
        encoder_layer = int(self.basedir.split('emb256_depth')[1][0])
        decoder_layer = int(self.basedir.split('decoder_depth')[1][0])

        if encoder_layer == 1:
            encoder_layer = 12
        if decoder_layer == 1:
            decoder_layer = 12

        return encoder_layer, decoder_layer
    
    def load_model(self):
        print(self.decoder_layer)
        if self.signal_type == 'all':
            model = OOOPHY_model(
                seq_len=1000, patch_size=100, in_chans=1, embed_dim=256, depth=self.encoder_layer, 
                decoder_embed_dim=128, decoder_depth=self.decoder_layer)
            
        elif self.signal_type != 'all':
            model = SingleSSL_model(
                seq_len=1000, patch_size=100, in_chans=1, embed_dim=256, depth=self.encoder_layer, 
                decoder_embed_dim=128, decoder_depth=self.decoder_layer)
        
        state_dict = torch.load(f'{self.odir}/model_checkpoint.pt', map_location=self.device)
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        model.eval()
        model.to(self.device)
        
        print('model_loaded')
        
        return model

    def create_datasets(self, ecg_data, ppg_data, abp_data):
        if self.signal_type == 'ecg':
            return SingleSSL_model(torch.tensor(ecg_data, dtype=torch.float32))
        elif self.signal_type == 'ppg':
            return SingleSSL_model(torch.tensor(ppg_data, dtype=torch.float32))
        elif self.signal_type == 'abp':
            return SingleSSL_model(torch.tensor(abp_data, dtype=torch.float32))
        elif self.signal_type == 'all':
            return OOOPHY_M_Dataset(
                torch.tensor(ecg_data, dtype=torch.float32),
                torch.tensor(ppg_data, dtype=torch.float32),
                torch.tensor(abp_data, dtype=torch.float32)
            )
            
    def inference(self):
        model = self.load_model()
        
        valid_dataset = self.create_datasets(self.data['ecg_valid'], self.data['ppg_valid'], self.data['abp_valid'])
        test_dataset = self.create_datasets(self.data['ecg_test'], self.data['ppg_test'], self.data['abp_test'])
        train_dataset = self.create_datasets(self.data['ecg_train'], self.data['ppg_train'], self.data['abp_train'])

        if (self.signal_type == 'all'):
            valid_encoded, _, _, _ = all_mae_inference(valid_dataset, model, self.masking_type, self.BATCH_SIZE_FOR_DS, self.device)
            test_encoded, _, _, _ = all_mae_inference(test_dataset, model, self.masking_type, self.BATCH_SIZE_FOR_DS, self.device)
            train_encoded, _, _, _ = all_mae_inference(train_dataset, model, self.masking_type, self.BATCH_SIZE_FOR_DS, self.device)

        else:
            valid_encoded = single_inference(valid_dataset, model, self.BATCH_SIZE_FOR_DS, self.device)
            valid_encoded = np.vstack(valid_encoded)

            test_encoded = single_inference(test_dataset, model, self.BATCH_SIZE_FOR_DS, self.device)
            test_encoded = np.vstack(test_encoded)

            train_encoded = single_inference(train_dataset, model, self.BATCH_SIZE_FOR_DS, self.device)
            train_encoded = np.vstack(train_encoded)
            
        return train_encoded, valid_encoded, test_encoded

    
    def train_and_evaluate(self):

        train_encoded, valid_encoded, test_encoded = self.inference()
        train_encoded = torch.tensor(train_encoded)
        valid_encoded = torch.tensor(valid_encoded)
        test_encoded = torch.tensor(test_encoded)
        
        y_train, y_valid, y_test = self.data['y_train'], self.data['y_valid'], self.data['y_test']
        
        train_dataset = DownstreamDataset(train_encoded, y_train)
        train_data_loader = DataLoader(train_dataset, batch_size=self.BATCH_SIZE_FOR_DS, shuffle=True, num_workers=4) 
        valid_dataset = DownstreamDataset(valid_encoded, y_valid)
        valid_data_loader = DataLoader(valid_dataset, batch_size=self.BATCH_SIZE_FOR_DS, shuffle=False, num_workers=4) 
        test_dataset = DownstreamDataset(test_encoded, y_test)
        test_data_loader = DataLoader(test_dataset, batch_size=self.BATCH_SIZE_FOR_DS, shuffle=False, num_workers=4) 

        if self.model_type == 'reg':
            model = RegressionModel(train_encoded.shape[1], train_encoded.shape[2])
            criterion = nn.L1Loss()
        elif self.model_type == 'cls':
            model = ClassificationModel(train_encoded.shape[1], train_encoded.shape[2])
            criterion = nn.BCEWithLogitsLoss()
        elif self.model_type in ['cls & transformer', 'reg & transformer']:
            if self.signal_type == 'all':
                model = OOOPHY_M_Dataset(
                    seq_len=1000, patch_size=100, in_chans=1, embed_dim=256, depth=12, 
                    decoder_embed_dim=128, decoder_depth=4, pretrain=False, num_classes=1
                )
            elif self.signal_type != 'all':
                model = SingleSSL_model(
                    seq_len=1000, patch_size=100, in_chans=1, embed_dim=256, depth=12, 
                    decoder_embed_dim=128, decoder_depth=4, pretrain=False, num_classes=1
                )
            
            criterion = nn.BCEWithLogitsLoss() if self.model_type == 'cls & transformer' else nn.L1Loss()

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr) if self.optimizer_type == 'adam' else torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.9)
        
        trainer = Trainer(model, train_data_loader, valid_data_loader, criterion, optimizer, self.device, self.model_type, self.signal_type, self.odir + f'/downstream_task/{self.BATCH_SIZE_FOR_DS}batch_transformer_{self.target}_exp_lr{self.lr}_{self.optimizer_type}')
        model = trainer.train(epochs=500)

        return model, test_data_loader 
        
    def evaluate_and_store_results(self):
        
        model, test_data_loader = self.train_and_evaluate()
        
        if 'reg' in self.model_type:
            mae, ae_std, mpe, pe_std, rmse, mape, ape_std, predictions, actuals = evaluate_model_reg(model, test_data_loader, self.model_type, self.signal_type, self.device)
            result = {
                'signal_type': self.signal_type,
                'masking_type': self.masking_type,
                'mae': mae, 
                'ae_std': ae_std, 
                'mpe': mpe,
                'pe_std': pe_std,
                'rmse': rmse,
                'mape': mape,
                'ape_std': ape_std
            }

            if self.target in ['bmi_reg_no_filter', 'age_reg_no_filter']:
                pred_df = pd.DataFrame({'c': self.data['c_test'], 'pred': predictions.flatten(), 'actual': actuals.flatten()})
                pred_df_group = pred_df.groupby('c').mean()
                
                patient_mae = np.mean(np.abs(pred_df_group['pred'] - pred_df_group['actual']))
                patient_std = np.std(np.abs(pred_df_group['pred'] - pred_df_group['actual']))

                result.update({
                    'patients_mae': patient_mae,
                    'patient_std': patient_std
                })

        elif 'cls' in self.model_type:
            accuracy, recall, precision, precision_85, f1, auc, auprc, predictions, actuals = evaluate_model_cls(model, test_data_loader, self.model_type, self.signal_type, self.device)
            result = {
                'signal_type': self.signal_type,
                'masking_type': self.masking_type, 
                'accuracy': accuracy, 
                'recall': recall,
                'precision': precision,
                'precision_85': precision_85,
                'f1': f1,
                'auc': auc,
                'auprc': auprc
            }

        return result, {'signal_type': self.signal_type, 'masking_type': self.masking_type, 'pred': predictions, 'true': actuals}

    def process_results(self):
        result, result_val = self.evaluate_and_store_results()
        return result, result_val 
