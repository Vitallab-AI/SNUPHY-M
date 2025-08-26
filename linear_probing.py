from utils.set_device import seed_everything
from utils.downstream_data_loader import DataProcessor, ExperimentRunner
import pandas as pd
import pickle 

if __name__ == "__main__":
    
    data_processor = DataProcessor(config_path='./configs/downstream/linear_probing/linear_probing.yaml')
    target_config = data_processor.config['datasets'][3] # hypo_pred5
    general_config = data_processor.config['general']
    
    signal_type = 'all'
    masking_types = ['ecg', 'ppg', 'aline', 'ecg & ppg', 'all']
    model_type = target_config['model_type']
    target = target_config['name']
    lr = general_config['lr']
    optimizer = general_config['optimizer']
    random_seed = general_config['random_seed']
    batch_size = general_config['batch_size']

    seed_everything(random_seed)

    results = []
    results_val = []
    
    for ratio in [0.01, 0.1, 1]:
        for masking_type in masking_types:

            data = data_processor.prepare_dataset(target_config, ratio)
            
            y_train, y_valid, y_test = data_processor.select_target_columns(
                data['y_train'], data['y_valid'], data['y_test'], target)
            
            data['y_train'], data['y_valid'], data['y_test'] = y_train, y_valid, y_test
    
            base_dir = './result/filename/'
 
            runner = ExperimentRunner(data, base_dir, signal_type, target, lr, optimizer, model_type, masking_type, general_config['batch_size'])
            result, result_val = runner.process_results()
            
            results.append(result)
            results_val.append(result_val)
            
        df = pd.DataFrame(results)
        print(df)
        
        pickle.dump((results_val), open(base_dir + f'/downstream_task/{ratio}per_{batch_size}batch_{target}_exp_lr{lr}_{optimizer}_sch_layer_trainer_revise{random_seed}.pkl', 'wb'))
        df.to_csv(base_dir+f'/downstream_task/{ratio}per_{batch_size}batch_{target}_exp_lr{lr}_{optimizer}_sch_layer_trainer_revise{random_seed}.csv', index=False) 



            
