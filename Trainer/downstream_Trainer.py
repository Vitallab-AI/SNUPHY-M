import numpy as np 
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, f1_score, roc_curve, average_precision_score
import random
from tqdm import tqdm  
from sklearn.metrics import roc_auc_score
from utils.models import get_unique_random_numbers

class SSL_result:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device

    def encode(self, dataset, batch_size):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        encoded_samples = []
        
        ecg_decodeds = []
        ppg_decodeds = []
        abp_decodeds = []
        
        self.model.eval()
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = tuple(input.to(self.device) for input in inputs)
                encoded, ecg_decoded, ppg_decoded, abp_decoded, _ = self.model(*inputs)
                encoded_samples.append(encoded[:, 1:, :])
                
                ecg_decodeds.append(ecg_decoded)
                ppg_decodeds.append(ppg_decoded)
                abp_decodeds.append(abp_decoded)
                
        return torch.cat(encoded_samples, dim=0), torch.cat(ecg_decodeds, dim = 0), torch.cat(ppg_decodeds, dim = 0), torch.cat(abp_decodeds, dim = 0)

class RegressionModel(nn.Module):
    def __init__(self, time_steps, input_features):
        super(RegressionModel, self).__init__()
        self.linear = nn.Linear(time_steps * input_features, 1)

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)  
        output = self.linear(x)
        return output
    
class ClassificationModel(nn.Module):
    def __init__(self, time_steps, input_features):
        super(ClassificationModel, self).__init__()
        self.linear = nn.Linear(time_steps * input_features, 1)

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        x = self.linear(x)
        return x 
    
class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, downstream_task_type, signal_type, odir, patience=10):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.patience = patience
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.95)
        self.downstream_task_type = downstream_task_type
        self.signal_type = signal_type
        self.odir = odir

    def train(self, epochs):
        self.model.to(self.device)
        best_loss = np.inf
        epochs_no_improve = 0

        for epoch in range(epochs):  
            self.model.train()
            total_loss = 0
            train_loop = tqdm(self.train_loader, unit="batch")  # tqdm for the training loop
            for inputs, targets in train_loop:
                train_loop.set_description(f"Epoch {epoch+1}")

                inputs, targets = inputs.to(self.device), targets.to(self.device)
                self.optimizer.zero_grad()
                if ('transformer' in self.downstream_task_type)&(self.signal_type == 'all'):
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1), 'abp': inputs[:, 2].unsqueeze(1)}
                    masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_no_masking}
                    
                    outputs = self.model(inputs, masking_points, decoder = False)
                    
                    outputs = outputs.type(torch.FloatTensor) 
                    targets = targets.type(torch.FloatTensor) 
                    
                elif ('transformer' in self.downstream_task_type)&(self.signal_type == 'ecg & ppg'):
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1)}
                    masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking}
                    
                    outputs = self.model(inputs, masking_points, decoder = False)
                       
                elif ('transformer' in self.downstream_task_type)&(self.signal_type != 'all')&(self.signal_type != 'ecg & ppg'):
                    
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    print(cnt)
                    if cnt == 1:
                        continue

                    inputs = {'signal': inputs.float()} # [:,0]
                    masking_points = {'signal': all_no_masking}
                    
                    outputs = self.model(inputs, masking_points, decoder = False)

                    outputs = outputs.type(torch.FloatTensor) 
                    targets = targets.type(torch.FloatTensor) 
                    
                else:
                    outputs = self.model(inputs)
                    outputs = outputs.float()
                    targets = targets.float()
                
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            avg_train_loss = total_loss / len(self.train_loader)
            
            print('valid start')
            val_loss = self.validate()
            # self.scheduler.step()

            print(f'Epoch {epoch+1}, Training Loss: {avg_train_loss:.4f}, Validation Loss: {val_loss:.4f}')

            # Check early stopping
            if val_loss < best_loss:
                best_loss = val_loss
                epochs_no_improve = 0
                
                torch.save(self.model.state_dict(), f'{self.odir}model_checkpoint.pt')
                torch.save(self.model, f'{self.odir}model_structure.pth')
            
            else:
                epochs_no_improve += 1
                if epochs_no_improve == self.patience:
                    print('Early stopping triggered')
                    break
                
        return self.model  

    def validate(self):
        print('valid')
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                if ('transformer' in self.downstream_task_type)&(self.signal_type == 'all'):
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1), 'abp': inputs[:, 2].unsqueeze(1)}
                    masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_no_masking}
                    outputs = self.model(inputs, masking_points, decoder = False)
            
                    outputs = outputs.type(torch.FloatTensor) 
                    targets = targets.type(torch.FloatTensor) 
                    
                elif ('transformer' in self.downstream_task_type)&(self.signal_type == 'ecg & ppg'):
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1)}
                    masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking}
                    outputs = self.model(inputs, masking_points, decoder = False)
                    
                elif ('transformer' in self.downstream_task_type)&(self.signal_type != 'all')&(self.signal_type != 'ecg & ppg'):
                    cnt = len(inputs)
                    all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                    all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                    inputs = {'signal': inputs.float()} # [:,0]
                    masking_points = {'signal': all_no_masking}

                    outputs = self.model(inputs, masking_points, decoder = False)

                    outputs = outputs.type(torch.FloatTensor) 
                    targets = targets.type(torch.FloatTensor) 
                    
                else:
                    outputs = self.model(inputs)
                    outputs = outputs.float()
                    targets = targets.float()
                    
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.val_loader)
        return avg_loss


def single_inference(dataset, model, BATCH_SIZE, device):
    
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True) 

    test_cnt = len(dataset)
    test_all_masking_start_points = [get_unique_random_numbers(10) for _ in range(test_cnt)]

    step_i = 0
    total_encoded = []
    with torch.no_grad():
        for batch in loader:
            signal = batch
            signal = signal.to(device)
            
            model = model.to(device)
            
            all_masking_start_points = test_all_masking_start_points[step_i:step_i+BATCH_SIZE]
            all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                
            inputs = {'signal': signal}
            masking_point = {'signal': all_no_masking}
            encoded, _, _ = model(inputs, masking_point)
            
            total_encoded.append(encoded[:,1:,:].detach().cpu().numpy())
    
    return total_encoded


def all_mae_inference(dataset, model, masking_type, BATCH_SIZE, device):
    
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True) 

    test_cnt = len(dataset)
    test_all_masking_start_points = [get_unique_random_numbers(10) for _ in range(test_cnt)]

    step_i = 0
    total_encoded = []
    total_ecg_decoded = []
    total_ppg_decoded = []
    total_abp_decoded = []
    with torch.no_grad():
        for batch in loader:
            ecg, ppg, abp = batch

            all_masking_start_points = test_all_masking_start_points[step_i:step_i+BATCH_SIZE]

            step_i += BATCH_SIZE
            
            # gpu 로 x 를 이동 
            ecg, ppg, abp = ecg.to(device), ppg.to(device), abp.to(device)
            print(ecg.shape)

            all_masking_start_points = torch.tensor(all_masking_start_points).to(device)
            
            model = model.to(device)
            
            all_no_masking = [[] for _ in range(len(all_masking_start_points))]
            all_masking = torch.tensor(all_masking_start_points).to(device)
                
            inputs = {'ecg': ecg, 'ppg': ppg, 'abp': abp}
            if masking_type == 'ecg':
                masking_point = {'ecg': all_no_masking, 'ppg': all_masking, 'abp': all_masking}
            elif masking_type == 'ppg':
                masking_point = {'ecg': all_masking, 'ppg': all_no_masking, 'abp': all_masking}
            elif masking_type == 'abp':
                masking_point = {'ecg': all_masking, 'ppg': all_masking, 'abp': all_no_masking}
            elif masking_type == 'all':
                masking_point = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_no_masking}
            elif masking_type == 'ecg & ppg':
                masking_point = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_masking}

            encoded, ecg_decoded, ppg_decoded, abp_decoded, _ = model(inputs, masking_point)
            
            total_encoded.append(encoded[:,1:,:].detach().cpu().numpy())
            
            if masking_type == 'ecg':
                total_ecg_decoded.append(ecg.view(ecg.shape[0], -1).detach().cpu().numpy())
                total_ppg_decoded.append(ppg_decoded.detach().cpu().numpy())
                total_abp_decoded.append(abp_decoded.detach().cpu().numpy())
            elif masking_type == 'ppg':
                total_ecg_decoded.append(ecg_decoded.detach().cpu().numpy())
                total_ppg_decoded.append(ppg.view(ppg.shape[0], -1).detach().cpu().numpy())
                total_abp_decoded.append(abp_decoded.detach().cpu().numpy())
            elif masking_type == 'abp':
                total_ecg_decoded.append(ecg_decoded.detach().cpu().numpy())
                total_ppg_decoded.append(ppg_decoded.detach().cpu().numpy())
                total_abp_decoded.append(abp.view(abp.shape[0], -1).detach().cpu().numpy())
                
            elif masking_type == 'ecg & ppg':
                total_ecg_decoded.append(ecg.view(ecg.shape[0], -1).detach().cpu().numpy())
                total_ppg_decoded.append(ppg.view(ppg.shape[0], -1).detach().cpu().numpy())
                total_abp_decoded.append(abp_decoded.detach().cpu().numpy())
                            
    total_encoded = np.vstack(total_encoded)
    
    if masking_type != 'all':
        total_ecg_decoded = np.vstack(total_ecg_decoded)
        total_ppg_decoded = np.vstack(total_ppg_decoded)
        total_abp_decoded = np.vstack(total_abp_decoded)
        
        return total_encoded, total_ecg_decoded, total_ppg_decoded, total_abp_decoded
    
    else:
        return total_encoded, _, _, _

def evaluate_model_reg(model, data_loader, downstream_task_type, signal_type, device):
    model.eval()  
    predictions = []
    actuals = []
    with torch.no_grad(): 
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            if ('transformer' in downstream_task_type)&(signal_type == 'all'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1), 'abp': inputs[:, 2].unsqueeze(1)}
                masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
            
            elif ('transformer' in downstream_task_type)&(signal_type == 'ecg & ppg'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1)}
                masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
                
            elif ('transformer' in downstream_task_type)&(signal_type != 'all')&(signal_type != 'ecg & ppg'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'signal': inputs[:,0].unsqueeze(1)}
                masking_points = {'signal': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
            
                outputs = outputs.type(torch.FloatTensor) 
                targets = targets.type(torch.FloatTensor) 
                
            else:
                outputs = model(inputs)
            
            predictions.append(outputs.cpu().numpy())
            actuals.append(targets.cpu().numpy())
    
    predictions = np.concatenate(predictions, axis=0)
    actuals = np.concatenate(actuals, axis=0)

    mae = mean_absolute_error(actuals, predictions)
    ae_std = np.std(predictions - actuals)
    mpe = np.mean((predictions - actuals) / actuals) * 100
    pe_std = np.std((predictions - actuals) / actuals)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100  
    ape_std = np.std(np.abs((actuals - predictions) / actuals))
    
    print(f"Test MAE: {mae:.4f}")
    print(f"Test AE STD: {ae_std:.4f}")
    print(f"Test MPE: {mpe:.4f}")
    print(f"Test PE STD: {pe_std:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAPE: {mape:.2f}%")
    print(f"Test APE STD: {ape_std:.4f}")

    return mae, ae_std, mpe, pe_std, rmse, mape, ape_std, predictions, actuals


def evaluate_model_cls(model, data_loader, downstream_task_type, signal_type, device):
    model.eval()  
    predictions = []
    actuals = []
    probabilities = []
    
    with torch.no_grad():  
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            if ('transformer' in downstream_task_type)&(signal_type == 'all'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1), 'abp': inputs[:, 2].unsqueeze(1)}
                masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking, 'abp': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
                
            elif ('transformer' in downstream_task_type)&(signal_type == 'ecg & ppg'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'ecg': inputs[:,0].unsqueeze(1), 'ppg': inputs[:, 1].unsqueeze(1)}
                masking_points = {'ecg': all_no_masking, 'ppg': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
                
            elif ('transformer' in downstream_task_type)&(signal_type != 'all')&(signal_type != 'ecg & ppg'):
                cnt = len(inputs)
                all_masking_start_points = [get_unique_random_numbers(10) for _ in range(cnt)]

                all_no_masking = [[] for _ in range(len(all_masking_start_points))]
                inputs = {'signal': inputs.float()} # [:,0]
                masking_points = {'signal': all_no_masking}
                outputs = model(inputs, masking_points, decoder = False)
                
                outputs = outputs.type(torch.FloatTensor) 
                targets = targets.type(torch.FloatTensor) 

            else:
                outputs = model(inputs)
            
            probabilities.append(outputs.cpu().numpy())
            actuals.append(targets.cpu().numpy())
    
    probabilities = np.concatenate(probabilities, axis=0)
    actuals = np.concatenate(actuals, axis=0)
    
    predictions = (probabilities > 0.5).astype(int)

    fpr, tpr, thresholds = roc_curve(actuals, probabilities)
    youdens_index = tpr - fpr
    optimal_idx = np.argmax(youdens_index)
    optimal_threshold = thresholds[optimal_idx]
    
    predictions = (probabilities > optimal_threshold).astype(int)
    accuracy = accuracy_score(actuals, predictions)
    recall = recall_score(actuals, predictions)
    precision = precision_score(actuals, predictions)

    predictions_85 = (probabilities > 0.85).astype(int)
    precision_85 = precision_score(actuals, predictions_85)
    f1 = f1_score(actuals, predictions)
    auc = roc_auc_score(actuals, probabilities)
    auprc = average_precision_score(actuals, probabilities)
    
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Recall: {recall:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test F1 Score: {f1:.4f}")
    print(f"Test AUC: {auc:.4f}")
    print(f"Test AUPRC: {auprc:.4f}")

    return accuracy, recall, precision, precision_85, f1, auc, auprc, probabilities, actuals
