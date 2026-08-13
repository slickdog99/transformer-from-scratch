import torch
import torch.nn as nn
from torch.utils.data import Dataset

class bilingual_datasets(Dataset):
    def __init__(self,ds,src_txt,tgt_txt,src_tokenizer,tgt_tokenizer,seq_len):
        super().__init__()
        self.ds=ds
        self.seq_len=seq_len
        self.src_text=src_txt
        self.tgt_txt=tgt_txt
        self.src_tokenizer=src_tokenizer
        self.tgt_tokenizer=tgt_tokenizer

        self.sos=torch.tensor([tgt_tokenizer.token_to_id("[SOS]")],dtype=torch.int64)
        self.eos=torch.tensor([tgt_tokenizer.token_to_id("[EOS]")],dtype=torch.int64)
        self.pad=torch.tensor([tgt_tokenizer.token_to_id("[PAD]")],dtype=torch.int64)

    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self,idx):
        src_tgt_pair=self.ds[idx]
        src_lang=src_tgt_pair["translation"][self.src_text]
        tgt_lang=src_tgt_pair["translation"][self.tgt_txt]
        enc_tokens=self.src_tokenizer.encode(src_lang).ids
        dec_tokens=self.tgt_tokenizer.encode(tgt_lang).ids
        enc_padding=self.seq_len-len(enc_tokens)-2
        dec_padding=self.seq_len-len(dec_tokens)-1

        if enc_padding<0 or dec_padding<0:
            raise ValueError("Sentence too long")
        
        enc_input=torch.cat([self.sos,torch.tensor(enc_tokens,dtype=torch.int64),self.eos,torch.tensor([self.pad]*enc_padding,dtype=torch.int64)])
        dec_input=torch.cat([self.sos,torch.tensor(dec_tokens,dtype=torch.int64),torch.tensor([self.pad]*dec_padding,dtype=torch.int64)])
        label=torch.cat([torch.tensor(dec_tokens,dtype=torch.int64),self.eos,torch.tensor([self.pad]*dec_padding,dtype=torch.int64)])

        assert enc_input.size(0)==self.seq_len
        assert dec_input.size(0)==self.seq_len
        assert label.size(0)==self.seq_len

        return{
            "encoder_input":enc_input,
            "decoder_input":dec_input,
            "encoder_mask":(enc_input!=self.pad).unsqueeze(0).unsqueeze(0).int(),
            "decoder_mask":(dec_input!=self.pad).unsqueeze(0).int()&causal_mask(dec_input.size(0)),
            "label":label,
            "src_text":src_lang,
            "tgt_text":tgt_lang,
        }

def causal_mask(size):
    mask=torch.triu(torch.ones(1,size,size),diagonal=1).type(torch.int)
    return mask==0