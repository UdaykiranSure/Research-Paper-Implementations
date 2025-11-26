import torch 
from collections import Counter
from functools import partial
from datasets import load_dataset
from torch.utils.data import DataLoader

MIN_FREQUENCY = 50
CBOW_N_WORDS = 4
SKIPGRAM_N_WORDS = 4
MAX_SEQUENCE_LENGTH = 256


tokenise = lambda x: x.lower().strip().split()

def get_data_iterator(ds_name, ds_type, ds_dir):
    if ds_name == 'WikiText2':
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    elif ds_name == 'WikiText103':
        ds = load_dataset("wikitext", "wikitext-103-raw-v1")
    else:
        raise ValueError("Choose dataset from: WikiText2, WikiText103")

    return ds[ds_type]['text']

def build_vocab(data_iter, tokenise):
    counter = Counter()

    for text in data_iter:
        counter.update(tokenise(text))
    
    vocab = {'<UNK>' : 0}
    for word, freq in counter.items():
        if freq >= MIN_FREQUENCY:
            vocab[word] = len(vocab)
        
    return vocab

def make_text_pipeline(vocab,tokenise):
    def text_pipeline(x):
        return [vocab.get(token, 0) for token in tokenise(x)]
    return text_pipeline

def collate_cbow(batch, text_pipeline):
    batch_input, batch_output = [], []
    for text in batch:
        text_token_ids = text_pipeline(text)
        if len(text_token_ids) < 2*CBOW_N_WORDS + 1:
            continue
        if MAX_SEQUENCE_LENGTH:
            text_token_ids = text_token_ids[:MAX_SEQUENCE_LENGTH]
        
        for idx in range(len(text_token_ids) - CBOW_N_WORDS*2 - 1):
            window = text_token_ids[idx: idx + 2*CBOW_N_WORDS+1]
            input = window[:CBOW_N_WORDS] + window[CBOW_N_WORDS+1 :]
            output = window.pop(CBOW_N_WORDS)
            batch_input.append(input)
            batch_output.append(output)
    
    batch_input = torch.tensor(batch_input, dtype = torch.long)
    batch_output = torch.tensor(batch_output, dtype = torch.long)

    return batch_input, batch_output

def collate_skipgram(batch, text_pipeline):
    batch_input, batch_output = [],[]
    for text in batch:
        text_token_ids = text_pipeline(text)

        if len(text_token_ids) < 2*SKIPGRAM_N_WORDS +1:
            continue 
        if MAX_SEQUENCE_LENGTH:
            text_token_ids = text_token_ids[:MAX_SEQUENCE_LENGTH]
        
        for idx in range(len(text_token_ids)-2*SKIPGRAM_N_WORDS):
            outputs = text_token_ids[idx : idx+ 2*SKIPGRAM_N_WORDS + 1]
            input = outputs.pop(SKIPGRAM_N_WORDS)

            for output in outputs:
                batch_input.append(input)
                batch_output.append(output)
    batch_input = torch.tensor(batch_input, dtype = torch.long)
    batch_output = torch.tensor(batch_output, dtype = torch.long)
    return batch_input,batch_output

def get_dataloader_and_vocab(model_name, ds_name, ds_type, ds_dir,batch_size,  vocab = None):
    data_iter = get_data_iterator(ds_name, ds_type, ds_dir)

    if not vocab:
        vocab = build_vocab(data_iter, tokenise)
    text_pipeline = make_text_pipeline(vocab, tokenise)

    if model_name =='cbow':
        collate_fn = collate_cbow
    elif model_name == 'skipgram':
        collate_fn = collate_skipgram
    else:
        raise ValueError('Select models only from : cbow, skipgram')
    
    dataloader = DataLoader(
            dataset= data_iter,
            batch_size = batch_size,
            shuffle = True,
            collate_fn = partial(collate_fn, text_pipeline = text_pipeline)
    )
    return dataloader, vocab


