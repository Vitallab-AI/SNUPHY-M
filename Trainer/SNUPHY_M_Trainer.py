import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from tqdm import tqdm
from utils.losses import fn_loss
from utils.models import get_unique_random_numbers
from utils.save_plot import result_plot

class Trainer:
    def __init__(self, model, train_loader, val_loader, config_path, odir):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.odir = odir

        self.lr = self.config['learning_rate']
        self.gamma = self.config['gamma']
        self.num_epochs = self.config['num_epochs']
        self.batch_size = self.config['batch_size']
        self.patience = self.config['patience']
        self.masking_cnt = self.config['masking_cnt']

        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        # self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=self.gamma)
        self.criterion_ecg = nn.MSELoss()
        self.criterion_ppg = nn.MSELoss()
        self.criterion_abp = nn.MSELoss()

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if (device.type=='cuda') and (torch.cuda.device_count()>1):
            print('multi-gpu')
            model=nn.DataParallel(model, device_ids=[0, 1])

        self.device = device
        self.model = model.to(self.device)        
        
        model_device = next(self.model.parameters()).device
        print(f'Model is on device: {model_device}')
        
        self.best_loss = float('inf')
        self.counter = 0

    def _prepare_inputs(self, ecg, ppg, abp, ecg_start_points, ppg_start_points, abp_start_points):
        ecg, ppg, abp = ecg.to(self.device), ppg.to(self.device), abp.to(self.device)
        inputs = {'ecg': ecg, 'ppg': ppg, 'abp': abp}
        masking_points = {'ecg': torch.tensor(ecg_start_points).to(self.device),
                          'ppg': torch.tensor(ppg_start_points).to(self.device),
                          'abp': torch.tensor(abp_start_points).to(self.device)}
        
        ecg_start_points = torch.tensor(ecg_start_points).to(self.device)
        ppg_start_points = torch.tensor(ppg_start_points).to(self.device)
        abp_start_points = torch.tensor(abp_start_points).to(self.device)

        return inputs, masking_points

    def train(self):
        wandb.init(project='SNUPHY', name=f'{self.lr} multiply root modal emb revise')
        wandb.watch(self.model, log='all', log_freq=10)

        train_cnt = len(self.train_loader.dataset)

        train_random_start_points = self._generate_random_points(self.masking_cnt, train_cnt)
        train_random_ecg_start_points = self._generate_random_points(self.masking_cnt, train_cnt)
        train_random_ppg_start_points = self._generate_random_points(self.masking_cnt, train_cnt)
        train_random_abp_start_points = self._generate_random_points(self.masking_cnt, train_cnt)
        
        all_train_start_points = self._generate_random_points(20, train_cnt)
        
        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0.0
            accumulated_loss = 0.0

            with tqdm(self.train_loader, unit="batch") as tepoch:
                step_i_for_batch = 0
                for step_i, (ecg, ppg, abp) in enumerate(tepoch):
                    tepoch.set_description(f"Epoch {epoch+1}")
                    
                    inter_start_points, intra_ecg_start_points, intra_ppg_start_points, intra_abp_start_points, all_start_points = self._get_masking_points(
                        step_i_for_batch, train_random_start_points, train_random_ecg_start_points, train_random_ppg_start_points, train_random_abp_start_points, all_train_start_points)
                    
                    step_i_for_batch += self.batch_size


                    if (step_i % 10 == 0):                
                        ecg_start_index = inter_start_points
                        ppg_start_index = inter_start_points
                        abp_start_index = inter_start_points
                        
                    elif (step_i % 10 == 1):
                        ecg_start_index = intra_ecg_start_points
                        ppg_start_index = intra_ppg_start_points
                        abp_start_index = intra_abp_start_points
                                        
                    elif (step_i % 10 == 2)|(step_i % 10 == 8):
                        ecg_start_index = all_start_points
                        ppg_start_index = [[] for _ in range(len(all_start_points))]
                        abp_start_index = [[] for _ in range(len(all_start_points))]
                        
                    elif (step_i % 10 == 3):
                        ecg_start_index = [[] for _ in range(len(all_start_points))]
                        ppg_start_index = all_start_points
                        abp_start_index = [[] for _ in range(len(all_start_points))]
            
                    elif (step_i % 10 == 4):
                        ecg_start_index = [[] for _ in range(len(all_start_points))]
                        ppg_start_index = [[] for _ in range(len(all_start_points))]
                        abp_start_index = all_start_points
                        
                    elif (step_i % 10 == 5):
                        ecg_start_index = all_start_points
                        ppg_start_index = all_start_points
                        abp_start_index = [[] for _ in range(len(all_start_points))]
                        
                    elif (step_i % 10 == 6)|(step_i % 10 == 7):
                        ecg_start_index = all_start_points
                        abp_start_index = [[] for _ in range(len(all_start_points))]
                        aline_start_index = all_start_points
                        
                    else:
                        ecg_start_index = [[] for _ in range(len(all_start_points))]
                        ppg_start_index = all_start_points
                        abp_start_index = all_start_points
                    
                    inputs, masking_points = self._prepare_inputs(ecg, ppg, abp, ecg_start_index, ppg_start_index, abp_start_index)
                    
                    _, ecg_decoded, ppg_decoded, abp_decoded, masks = self.model(inputs, masking_points)
                    
                    ecg = ecg.to(ecg_decoded.device)
                    ppg = ppg.to(ppg_decoded.device)
                    abp = abp.to(abp_decoded.device)
    
                    total_loss, rmse_ecg, corr_ecg, rmse_ppg, corr_ppg, rmse_abp, corr_abp, ecg_loss, ppg_loss, abp_loss  = fn_loss(ecg, ppg, abp, ecg_decoded, ppg_decoded, abp_decoded, self.criterion_ecg, self.criterion_ppg, self.criterion_abp)

                    total_loss.backward()
                    accumulated_loss += total_loss.item()

                    if (step_i + 1) % 10 == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        train_loss += accumulated_loss
                        tepoch.set_postfix(loss=accumulated_loss)
                        accumulated_loss = 0

            avg_train_loss = train_loss / len(self.train_loader)
 
            wandb.log({'Epoch': epoch, 'train loss': avg_train_loss, 'train rmse_ecg': rmse_ecg, 'train corr_ecg': corr_ecg, 'train rmse_ppg': rmse_ppg, 
                        'train corr_ppg': corr_ppg, 'train rmse_abp': rmse_abp, 'train corr_abp': corr_abp, 'train ecg_loss': ecg_loss, 'train ppg_loss': ppg_loss, 'train abp_loss': abp_loss})
            
            self._validate(epoch)

            if self.counter > self.patience:
                print("Early stopping")
                break
        
        print(f"Epoch [{epoch+1}/{epoch}] - Train loss: {avg_train_loss:.7f}")

        random_idx_plot = [0, 50, 70, 100, 150]
        result_plot(f'{self.odir}{epoch+1}_ecg_train_result.png', random_idx_plot, ecg, ecg_decoded, ecg_start_index, 'ecg')
        result_plot(f'{self.odir}{epoch+1}_ppg_train_result.png', random_idx_plot, ppg, ppg_decoded, ppg_start_index, 'ppg')
        result_plot(f'{self.odir}{epoch+1}_abp_train_result.png', random_idx_plot, abp, abp_decoded, abp_start_index, 'abp')

        # self._save_losses(self.odir)

    def _validate(self, epoch):
        val_loss = 0.0
        self.model.eval()
        
        val_cnt = len(self.val_loader.dataset)
        
        val_random_start_points = self._generate_random_points(self.masking_cnt, val_cnt)
        val_random_ecg_start_points = self._generate_random_points(self.masking_cnt, val_cnt)
        val_random_ppg_start_points = self._generate_random_points(self.masking_cnt, val_cnt)
        val_random_abp_start_points = self._generate_random_points(self.masking_cnt, val_cnt)
        
        all_val_start_points = self._generate_random_points(20, val_cnt)

        with torch.no_grad():
            step_i_for_batch = 0
            for step_i, (ecg, ppg, abp) in enumerate(self.val_loader):
                inter_start_points, intra_ecg_start_points, intra_ppg_start_points, intra_abp_start_points, all_start_points = self._get_masking_points(
                    step_i_for_batch, val_random_start_points, val_random_ecg_start_points, val_random_ppg_start_points, val_random_abp_start_points, all_val_start_points)
                
                step_i_for_batch += self.batch_size

                if (step_i % 10 == 0):                
                    ecg_start_index = inter_start_points
                    ppg_start_index = inter_start_points
                    abp_start_index = inter_start_points
                    
                elif (step_i % 10 == 1):
                    ecg_start_index = intra_ecg_start_points
                    ppg_start_index = intra_ppg_start_points
                    abp_start_index = intra_abp_start_points
                                    
                elif (step_i % 10 == 2)|(step_i % 10 == 8):
                    ecg_start_index = all_start_points
                    ppg_start_index = [[] for _ in range(len(all_start_points))]
                    abp_start_index = [[] for _ in range(len(all_start_points))]
                    
                elif (step_i % 10 == 3):
                    ecg_start_index = [[] for _ in range(len(all_start_points))]
                    ppg_start_index = all_start_points
                    abp_start_index = [[] for _ in range(len(all_start_points))]
        
                elif (step_i % 10 == 4):
                    ecg_start_index = [[] for _ in range(len(all_start_points))]
                    ppg_start_index = [[] for _ in range(len(all_start_points))]
                    abp_start_index = all_start_points
                    
                elif (step_i % 10 == 5):
                    ecg_start_index = all_start_points
                    ppg_start_index = all_start_points
                    abp_start_index = [[] for _ in range(len(all_start_points))]
                    
                elif (step_i % 10 == 6)|(step_i % 10 == 7):
                    ecg_start_index = all_start_points
                    abp_start_index = [[] for _ in range(len(all_start_points))]
                    aline_start_index = all_start_points
                    
                else:
                    ecg_start_index = [[] for _ in range(len(all_start_points))]
                    ppg_start_index = all_start_points
                    abp_start_index = all_start_points
                
                inputs, masking_points = self._prepare_inputs(ecg, ppg, abp, ecg_start_index, ppg_start_index, abp_start_index)

                _, ecg_decoded, ppg_decoded, abp_decoded, masks = self.model(inputs, masking_points)
            
                ecg = ecg.to(ecg_decoded.device)
                ppg = ppg.to(ppg_decoded.device)
                abp = abp.to(abp_decoded.device)

                total_loss, rmse_ecg, corr_ecg, rmse_ppg, corr_ppg, rmse_abp, corr_abp, ecg_loss, ppg_loss, abp_loss  = fn_loss(ecg, ppg, abp, ecg_decoded, ppg_decoded, abp_decoded, self.criterion_ecg, self.criterion_ppg, self.criterion_abp)
                val_loss += total_loss.item()

            avg_val_loss = val_loss / len(self.val_loader)
            wandb.log({'Epoch': epoch, 'valid loss': avg_val_loss, 'valid rmse_ecg': rmse_ecg, 'valid corr_ecg': corr_ecg, 'valid rmse_ppg': rmse_ppg, 
                       'valid corr_ppg': corr_ppg, 'valid rmse_abp': rmse_abp, 'valid corr_abp': corr_abp, 'valid ecg_loss': ecg_loss, 'valid ppg_loss': ppg_loss, 'valid abp_loss': abp_loss})

            print(f"Epoch [{epoch+1}/{epoch}] - Val Loss: {avg_val_loss:.7f}")

            if avg_val_loss < self.best_loss:
                self.best_loss = avg_val_loss
                self.counter = 0
                torch.save(self.model.state_dict(), f'{self.odir}model_checkpoint.pt')
            else:
                self.counter += 1
                    
            random_idx_plot = [0, 50, 70, 100, 150]
            result_plot(f'{self.odir}{epoch+1}_ecg_valid_result.png', random_idx_plot, ecg, ecg_decoded, ecg_start_index, 'ecg')
            result_plot(f'{self.odir}{epoch+1}_ppg_valid_result.png', random_idx_plot, ppg, ppg_decoded, ppg_start_index, 'ppg')
            result_plot(f'{self.odir}{epoch+1}_abp_valid_result.png', random_idx_plot, abp, abp_decoded, abp_start_index, 'abp')

    def _generate_random_points(self, masking_cnt, count):
        return [get_unique_random_numbers(masking_cnt) for _ in range(count)]

    def _get_masking_points(self, step_i, train_random_start_points, train_random_ecg_start_points, train_random_ppg_start_points, train_random_abp_start_points, all_train_start_points):
        inter_start_points = train_random_start_points[step_i:step_i + self.batch_size]
        intra_ecg_start_points = train_random_ecg_start_points[step_i:step_i + self.batch_size]
        intra_ppg_start_points = train_random_ppg_start_points[step_i:step_i + self.batch_size]
        intra_abp_start_points = train_random_abp_start_points[step_i:step_i + self.batch_size]
        all_start_points = all_train_start_points[step_i:step_i + self.batch_size]
        
        return inter_start_points, intra_ecg_start_points, intra_ppg_start_points, intra_abp_start_points, all_start_points
