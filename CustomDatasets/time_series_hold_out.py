import numpy as np
import pickle
import os
import h5py
import random

class Dataloader_and_split:
    def __init__(self, basepath, type_):
        self.base_path = basepath
        self.type_ = type_

    def get_sorted_file_list(self):
        if self.type_ == 'pretrain':
            file_path = [f for f in os.listdir(self.base_path) if f.endswith('.pkl')]
            
            files = sorted(file_path, key=lambda x: (x.split('_')[1], x.split('_')[2]))
            files = [filename for filename in files if int(filename.split('_')[1])]

        return files

    def load_data(self, file_list):
        data_dict = {}
        for filename in file_list:
            file_path = os.path.join(self.base_path, filename)
            if self.type_ == 'pretrain':
                with open(file_path, 'rb') as f:
                    ecg, ppg, abp, _, _ = pickle.load(f)
                    data = {
                        'ecg': ecg.astype(np.float32),
                        'ppg': ppg.astype(np.float32),
                        'abp': abp.astype(np.float32),
                        'filename': [filename] * len(ecg)
                    }
                    data_dict[filename] = data
                    
            elif self.type_ == 'downstream' and 'biased' not in self.base_path and 'demo' not in self.base_path:
                with open(file_path, 'rb') as f:
                    x, y = pickle.load(f)
                    
                    if 'demo' in self.base_path:
                        y = y.reshape(-1, y.shape[2])
                        print(len(y))
                        y[:, 1] = np.where(y[:, 1] == 'F', False, np.where(y[:, 1] == 'M', True, y[:, 1]))
                                        
                        heights = y[:,2]        
                        weights = y[:,3]
                        
                        bmi = weights / (heights ** 2) * 10000
                        y = np.column_stack((y, bmi))

                    data = {
                        'ecg': x[:,:,0].astype(np.float32),
                        'ppg': x[:,:,1].astype(np.float32),
                        'abp': x[:,:,2].astype(np.float32),
                        'y': y.astype(np.float32),
                        'filename': [filename] * len(x[:,:,0])
                    }
                    
                    data_dict[filename] = data
    
            elif self.type_ == 'downstream' and 'hypo' in self.base_path:
                array = np.load(os.path.join(self.base_path, filename), allow_pickle=True)
                
                data = {
                    'ecg': np.array(array[1]).astype(np.float32),
                    'ppg': np.array(array[2]).astype(np.float32),
                    'abp': np.array(array[0]).astype(np.float32),
                    'y': np.array(array[3]).astype(int),
                    'filename': [filename] * len(array[0])
                }
                                
                data_dict[filename] = data

        return data_dict

    def remove_nan_rows(self, data):
        for filename, sub_data in data.items():
            
            if len(sub_data['abp']) == 0:
                continue

            non_nan_indices = ~np.isnan(sub_data['abp']).any(axis=1)
            if self.type_ == 'pretrain':
                keys = ['ecg', 'ppg', 'abp']
            elif self.type_ == 'downstream':
                keys = ['ecg', 'ppg', 'abp', 'y']
            for key in keys:
                sub_data[key] = sub_data[key][non_nan_indices]
            data[filename] = sub_data
        return data
    
    '''
    def replace_if_difference_greater_than_10(self, data):
        for filename, sub_data in data.items():
            arr = sub_data['abp']
            
            if len(arr) == 0:
                continue

            differences = np.abs(arr[:, 0] - arr[:, 1])
            mask = differences >= 10
            arr[mask, 0] = arr[mask, 1]
            sub_data['abp'] = arr
            data[filename] = sub_data
        print(len(data))
        return data
    '''

    def split_data(self, file_list, split_ratios=(0.6, 0.2, 0.2)):
        
        if self.type_ == 'pretrain':
            sorted_files = self.get_sorted_file_list()
        elif self.type_ == 'downstream':
            # random.shuffle(file_list)
            sorted_files = file_list
            
        total_files = len(sorted_files)
        train_end = int(total_files * split_ratios[0])
        valid_end = train_end + int(total_files * split_ratios[1])
        
        print(sorted_files)
        
        train_files = sorted_files[:train_end]
        valid_files = sorted_files[train_end:valid_end]
        test_files = sorted_files[valid_end:]
        
        print('train files: ', train_files)

        train_data = self.load_data(train_files)
        valid_data = self.load_data(valid_files)
        test_data = self.load_data(test_files)
        
        train_data = self.remove_nan_rows(train_data)
        valid_data = self.remove_nan_rows(valid_data)
        test_data = self.remove_nan_rows(test_data)

        # train_data = self.replace_if_difference_greater_than_10(train_data)
        # valid_data = self.replace_if_difference_greater_than_10(valid_data)
        # test_data = self.replace_if_difference_greater_than_10(test_data)

        return train_data, valid_data, test_data
    
    def save_to_hdf5(self, train_data, valid_data, test_data, save_filename):
        with h5py.File(save_filename, 'w') as f:
            train_grp = f.create_group('train')
            valid_grp = f.create_group('valid')
            test_grp = f.create_group('test')
            
            def save_group_data(group, data):
                for file_name, sub_data in data.items():
                    file_grp = group.create_group(file_name)
                    for key, value in sub_data.items():
                        file_grp.create_dataset(key, data=value)
            
            save_group_data(train_grp, train_data)
            save_group_data(valid_grp, valid_data)
            save_group_data(test_grp, test_data)
            
    def load_from_hdf5(self, filename):
        data = {'train': {}, 'valid': {}, 'test': {}}
        
        with h5py.File(filename, 'r') as f:
            if self.type_ == 'pretrain':
                for dataset in ['train', 'valid', 'test']:
                    group = f[dataset]
                    for file_name in group:
                        file_grp = group[file_name]
                        data[dataset][file_name] = {
                            'ecg': np.array(file_grp['ecg']),
                            'ppg': np.array(file_grp['ppg']),
                            'abp': np.array(file_grp['abp']),
                            'filename': np.array([file_name] * len(file_grp['ecg']))
                        }
                        
            elif self.type_ == 'downstream':
                for dataset in ['train', 'valid', 'test']:
                    group = f[dataset]
                    for file_name in group:
                        file_grp = group[file_name]
                        data[dataset][file_name] = {
                            'ecg': np.array(file_grp['ecg']),
                            'ppg': np.array(file_grp['ppg']),
                            'abp': np.array(file_grp['abp']),
                            'y': np.array(file_grp['y']),
                            'c': np.array([file_name] * len(file_grp['ecg']))
                        }
        return data['train'], data['valid'], data['test']
