import os
import torch
import torch.nn as nn
import yaml
import argparse
from dataloader import get_dataloader_and_vocab
from trainer import Trainer
from helper import (
    get_model_class,
    get_optimizer_class,
    get_lr_scheduler,
    save_config,
    save_vocab,
)




def train(config):
    if not os.path.exists(config['model_dir']):
        os.makedirs(config['model_dir'])

    train_dataloader, vocab = get_dataloader_and_vocab(
        model_name=config['model_name'],
        ds_name= config['dataset'],
        ds_type= 'train',
        ds_dir= config['data_dir'],
        batch_size= config['val_batch_size'],
        vocab=None
    )

    val_dataloader, _ = get_dataloader_and_vocab(
        model_name=config['model_name'],
        ds_name= config['dataset'],
        ds_type='test',
        ds_dir= config['data_dir'],
        batch_size= config['train_batch_size'],
        vocab=vocab
    )

    vocab_size = len(vocab)
    print(f'Vocabulary Size: {vocab_size }')

    model_class = get_model_class(config['model_name'])
    model = model_class(vocab_size)
    criterion = nn.CrossEntropyLoss()

    optimizer_class = get_optimizer_class('Adam')
    optimizer = optimizer_class(model.parameters(), lr = config['learning_rate'] )
    lr_scheduler = get_lr_scheduler(optimizer, config['epochs'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    trainer = Trainer(
        model = model,
        epochs= config['epochs'],
        train_dataloader= train_dataloader,
        train_steps= config['train_steps'],
        val_dataloader= val_dataloader,
        val_steps= config['val_steps'],
        criterion=criterion,
        device = device,
        optimizer= optimizer,
        lr_scheduler=lr_scheduler,
        model_dir=config['model_dir'],
        model_name=config['model_name'],
        checkpoint_freq=config['checkpoint_frequency'],
    )

    trainer.train()
    print("Training finished.")

    trainer.save_model()
    trainer.save_loss()
    save_vocab(vocab, config["model_dir"])
    save_config(config, config["model_dir"])
    print("Model artifacts saved to folder:", config["model_dir"])

if __name__ == '__main__':
    # parser = argparse.ArgumentParser()
    # parser.add_argument(name = '--config', type = str, required=True, help='add path to yaml config file')
    # args = parser.parse_args()
    config_path = 'configs/skipgram/config.yaml'
    with open(config_path , 'r') as stream:
        config = yaml.safe_load(stream)
    train(config)