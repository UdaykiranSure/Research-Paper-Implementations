import datasets
import numpy as np
from torch.utils.data import DataLoader
import torch
import yaml
from dataloader import get_dataloader_and_vocab
ds = datasets.load_dataset("wikitext", "wikitext-2-raw-v1") 
dataloader = DataLoader(dataset = ds)

a = [1,2,3,4,5,6]
c = a[:5]
b = a.pop(2)

with open('./config.yaml', 'rb') as stream:
    config = yaml.safe_load(stream)
train_dataloader, vocab = get_dataloader_and_vocab(
        model_name=config['model_name'],
        ds_name= config['dataset'],
        ds_type= 'train',
        ds_dir= config['data_dir'],
        batch_size= config['val_batch_size'],
        vocab=None
    )

for i,(inputs, output) in enumerate(train_dataloader):
    print(inputs.shape, output.shape)
loss = []
for i in range(4):
    loss.append(torch.randn(1))
np.mean(loss)