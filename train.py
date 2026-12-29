import argparse
import json
import logging
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from dataset import SequenceDataLoader
from model.model import E2VIDRecurrent
from trainer import Trainer


def set_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_logger(log_path):
    logger = logging.getLogger('train')
    logger.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler())
    return logger


def get_data_loaders(config):
    cfg_data = config['data']
    num_bins = config['arch']['args']['unet_kwargs']['num_bins']
    data_loader = SequenceDataLoader(
        cfg_data['train_file'], cfg_data['batch_size'], shuffle=True, num_workers=cfg_data['num_workers'],
        sequence_length=cfg_data['sequence_length'],
        proba_pause_when_running=cfg_data['proba_pause_when_running'],
        proba_pause_when_paused=cfg_data['proba_pause_when_paused'],
        noise_kwargs=cfg_data['noise_kwargs'], hot_pixel_kwargs=cfg_data['hot_pixel_kwargs'],
        dataset_kwargs={'num_bins': num_bins, 'crop_size': cfg_data['crop_size'], 'random_flip': True})
    # validation uses full frames, without augmentation
    valid_data_loader = SequenceDataLoader(
        cfg_data['valid_file'], cfg_data['valid_batch_size'], shuffle=False,
        num_workers=cfg_data['valid_num_workers'], sequence_length=cfg_data['sequence_length'],
        dataset_kwargs={'num_bins': num_bins})
    return data_loader, valid_data_loader


def main(config_path):
    with open(config_path) as f:
        config = json.load(f)

    # each training gets its own folder, named with its start time
    run_dir = Path(config['trainer']['save_dir']) / datetime.now().strftime(r'%y%m%d_%H%M%S')
    run_dir.mkdir(parents=True)
    shutil.copy(config_path, run_dir / 'config.json')
    logger = get_logger(run_dir / 'train.log')

    set_seeds(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_loader, valid_data_loader = get_data_loaders(config)
    model = E2VIDRecurrent(**config['arch']['args'])
    logger.info(model)
    logger.info('Trainable parameters: {}'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    optimizer = torch.optim.Adam(model.parameters(), **config['optimizer'])

    trainer = Trainer(model, optimizer, config, data_loader, valid_data_loader, device, run_dir, logger)
    trainer.train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HyperE2VID training')
    parser.add_argument('-c', '--config', default='config/hypere2vid.json', type=str, help='config file path')
    args = parser.parse_args()
    main(args.config)
