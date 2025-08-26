import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from tqdm import tqdm
from utils.losses import single_ssl_fn_loss
from utils.models import get_unique_random_numbers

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
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=self.gamma)
        self.criterion_signal = nn.MSELoss()

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if (device.type=='cuda') and (torch.cuda.device_count()>1):
            print('multi-gpu')
            model=nn.DataParallel(model, device_ids=[0, 1, 2, 3])

        self.device = device
        self.model = model.to(self.device)        
        
        model_device = next(self.model.parameters()).device
        print(f'Model is on device: {model_device}')
        
        self.best_loss = float('inf')
        self.counter = 0

    def _prepare_inputs(self, signal, signal_start_points):
        signal = signal.to(self.device)
        inputs = {'signal': signal}
        masking_points = {'signal': torch.tensor(signal_start_points).to(self.device)}
        return inputs, masking_points

    def train(self):
        wandb.init(project='OOOPHY', name=f'{self.lr} single ssl')
        wandb.watch(self.model, log='all', log_freq=10)

        train_cnt = len(self.train_loader.dataset)
        train_random_start_points = self._generate_random_points(self.masking_cnt, train_cnt)

        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0.0
            accumulated_loss = 0.0

            with tqdm(self.train_loader, unit="batch") as tepoch:
                step_i_for_batch = 0
                for step_i, (signal) in enumerate(tepoch):
                    tepoch.set_description(f"Epoch {epoch+1}")
                                    
                    signal_start_index = train_random_start_points[step_i_for_batch: step_i_for_batch + self.batch_size]
                    
                    step_i_for_batch += self.batch_size

                    inputs, masking_points = self._prepare_inputs(signal, signal_start_index)
                    
                    _, decoded, masks = self.model(inputs, masking_points)
                    
                    signal = signal.to(decoded.device)
                    
                    total_loss = single_ssl_fn_loss(signal, decoded, self.criterion_signal)

                    total_loss.backward()
                    accumulated_loss += total_loss.item()

                    if (step_i + 1) % 7 == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        train_loss += accumulated_loss
                        tepoch.set_postfix(loss=accumulated_loss)
                        accumulated_loss = 0

            avg_train_loss = train_loss / len(self.train_loader)
 
            wandb.log({'Epoch': epoch, 'train loss': avg_train_loss})
            self._validate(epoch)

            if self.counter > self.patience:
                print("Early stopping")
                break
        
        print(f"Epoch [{epoch+1}/{epoch}] - Train loss: {avg_train_loss:.7f}")

        # self._save_losses(self.odir)

    def _validate(self, epoch):
        val_loss = 0.0
        self.model.eval()
        
        val_cnt = len(self.val_loader.dataset)
        val_random_start_points = self._generate_random_points(self.masking_cnt, val_cnt)

        with torch.no_grad():
            step_i_for_batch = 0
            for step_i, (signal) in enumerate(self.val_loader):
                
                signal_start_index = val_random_start_points[step_i_for_batch: step_i_for_batch + self.batch_size]
                step_i_for_batch += self.batch_size

                inputs, masking_points = self._prepare_inputs(signal, signal_start_index)

                _, decoded, masks = self.model(inputs, masking_points)
            
                signal = signal.to(decoded.device)

                total_loss = single_ssl_fn_loss(signal, decoded, self.criterion_signal)

                val_loss += total_loss.item()

            avg_val_loss = val_loss / len(self.val_loader)
            wandb.log({'Epoch': epoch, 'valid loss': avg_val_loss})
            
            print(f"Epoch [{epoch+1}/{epoch}] - Val Loss: {avg_val_loss:.7f}")

            if avg_val_loss < self.best_loss:
                self.best_loss = avg_val_loss
                self.counter = 0
                torch.save(self.model.state_dict(), f'{self.odir}model_checkpoint.pt')
            else:
                self.counter += 1
                if self.counter > 5:
                    self.scheduler.step()
                    
    def _generate_random_points(self, masking_cnt, count):
        return [get_unique_random_numbers(masking_cnt) for _ in range(count)]
