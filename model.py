import torch
import torch.nn as nn
import math

class input_embeddings(nn.Module):
    def __init__(self,vocab_size:int,d_model:int):
        super().__init__()
        self.vocab_size=vocab_size
        self.d_model=d_model
        self.embedding=nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embedding(x) * math.sqrt(self.d_model)     
class positional_embedding(nn.Module):
    def __init__(self,d_model:int,seq_len:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.seq_len=seq_len
        self.dropout=nn.Dropout(dropout)
        
        pe=torch.zeros(seq_len,d_model)
        position=torch.arange(0,seq_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))

        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        pe=pe.unsqueeze(0)
        self.register_buffer('pe',pe)

    def forward(self,x):
        x=x+(self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)
        
class normalization(nn.Module):
    def __init__(self,features:int,eps:float=10**-6):
        super().__init__()
        self.eps=eps
        self.alpha=nn.Parameter(torch.ones(features))
        self.bias=nn.Parameter(torch.zeros(features))

    def forward(self,x):
        mean=x.mean(dim=-1,keepdim=True)
        std=x.std(dim=-1,keepdim=True)
        return self.alpha*(x-mean)/(std+self.eps)+self.bias
class feed_forward_network(nn.Module):
    def __init__(self,d_model:int,dff:int,dropout:float):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.l1=nn.Linear(d_model,dff)
        self.l2=nn.Linear(dff,d_model)

    def forward(self,x):
        return self.l2(torch.relu(self.dropout(self.l1(x))))

class multihead_attention_block(nn.Module):
    def __init__(self,d_model:int,h:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.h=h
        self.dropout=nn.Dropout(dropout)

        assert d_model%h==0

        self.d_k=d_model//h
        self.w_q=nn.Linear(d_model,d_model,bias=False)
        self.w_k=nn.Linear(d_model,d_model,bias=False)
        self.w_v=nn.Linear(d_model,d_model,bias=False)
        self.w_o=nn.Linear(d_model,d_model,bias=False)        

    def attention(self,query,key,value,mask,dropout=nn.Dropout):
        d_k=query.shape[-1]
        attention_scores=query@key.transpose(-2,-1)/math.sqrt(d_k)
        if mask is not None:
            attention_scores.masked_fill_(mask==0,-1e9)
        attention_scores=attention_scores.softmax(dim=-1)
        if dropout is not None:
            attention_scores=dropout(attention_scores)

        return attention_scores@value,attention_scores

    def forward(self,q,k,v,mask):
        query=self.w_q(q)
        key=self.w_k(k)
        value=self.w_v(v)

        query=query.view(query.shape[0],query.shape[1],self.h,self.d_k).transpose(1,2)
        key=key.view(key.shape[0],key.shape[1],self.h,self.d_k).transpose(1,2)
        value=value.view(value.shape[0],value.shape[1],self.h,self.d_k).transpose(1,2)

        x,attention_scores=self.attention(query,key,value,mask,self.dropout)
        self.attention_scores=attention_scores

        x=x.transpose(1,2).contiguous().view(x.shape[0],-1,self.h*self.d_k)

        return self.w_o(x)

class residual_connection(nn.Module):
    def __init__(self,features:int,dropout:float):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.norm=normalization(features)

    def forward(self,x,sublayer):
        return x+self.dropout(sublayer(self.norm(x)))
        
class encoder(nn.Module):
    def __init__(self,features:int,layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=normalization(features)

    def forward(self,x,mask):
        for layer in self.layers:
            x=layer(x,mask)
        return self.norm(x)    
        
class encoder_block(nn.Module):
    def __init__(self,dropout:float,features:int,self_attention:multihead_attention_block,feed_forward_block:feed_forward_network):
        super().__init__()
        self.self_attention=self_attention
        self.feed_forward_block=feed_forward_block
        self.residual_connections=nn.ModuleList([residual_connection(features,dropout)for _ in range(2)])

    def forward(self,x,src_mask):
        x=self.residual_connections[0](x,lambda x:self.self_attention(x,x,x,src_mask))
        x=self.residual_connections[1](x,self.feed_forward_block)
        return x


class decoder_block(nn.Module):
    def __init__(self,features:int,self_attention:multihead_attention_block,cross_attention:multihead_attention_block,feed_forward_block:feed_forward_network,dropout:float):
        super().__init__()
        self.self_attention=self_attention
        self.cross_attention=cross_attention
        self.feed_forward_block=feed_forward_block
        self.residual_connections=nn.ModuleList([residual_connection(features,dropout)for _ in range(3)])

    def forward(self,x,encoder_output,src_mask,tgt_mask):
        x=self.residual_connections[0](x,lambda x:self.self_attention(x,x,x,tgt_mask)) 
        x=self.residual_connections[1](x,lambda x:self.cross_attention(x,encoder_output,encoder_output,src_mask))
        x=self.residual_connections[2](x,self.feed_forward_block)
        return x
    
class decoder(nn.Module):
    def __init__(self,features:int,layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=normalization(features)

    def forward(self,x,encoder_output,src_mask,tgt_mask):
        for layer in self.layers:
            x=layer(x,encoder_output,src_mask,tgt_mask)
        return self.norm(x)
    
class projection_layer(nn.Module):
    def __init__(self,d_model:int,vocab_size:int):
        super().__init__()
        self.proj=nn.Linear(d_model,vocab_size)

    def forward(self,x):
        return self.proj(x)
    
class transformer(nn.Module):
    def __init__(self,encoder:encoder,decoder:decoder,src_embed:input_embeddings,tgt_embed:input_embeddings,src_pos:positional_embedding,tgt_pos:positional_embedding,projection:projection_layer):
        super().__init__()
        self.encoder=encoder
        self.decoder=decoder
        self.src_embed=src_embed
        self.tgt_embed=tgt_embed
        self.src_pos=src_pos
        self.tgt_pos=tgt_pos
        self.projection=projection

    def encode(self,src:torch.tensor,src_mask:torch.tensor):
        src=self.src_embed(src)
        src=self.src_pos(src)
        return self.encoder(src,src_mask)
    
    def decode(self,tgt:torch.tensor,encoder_output:torch.tensor,src_mask:torch.tensor,tgt_mask:torch.tensor):
        tgt=self.tgt_embed(tgt)
        tgt=self.tgt_pos(tgt)
        return self.decoder(tgt,encoder_output,src_mask,tgt_mask)
    
    def project(self,x):
        return self.projection(x)


def build_transformer(src_vocab_size:int,tgt_vocab_size:int,src_seq_len:int,tgt_seq_len:int,d_model:int=512,n:int=6,h:int=8,dropout:float=0.1,dff:int=2048):
    src_embed=input_embeddings(src_vocab_size,d_model)
    tgt_embed=input_embeddings(tgt_vocab_size,d_model)

    src_pos=positional_embedding(d_model,src_seq_len,dropout)
    tgt_pos=positional_embedding(d_model,tgt_seq_len,dropout)

    encoder_blocks=[]
    for _ in range(n):
        encoder_self_attention_block=multihead_attention_block(d_model,h,dropout)
        feed_forward_block=feed_forward_network(d_model,dff,dropout)
        encode_block=encoder_block(dropout,d_model,encoder_self_attention_block,feed_forward_block)
        encoder_blocks.append(encode_block)

    decoder_blocks=[]
    for _ in range(n):
        decoder_self_attention=multihead_attention_block(d_model,h,dropout)
        decoder_cross_attention=multihead_attention_block(d_model,h,dropout)
        decoder_feed_forward_block=feed_forward_network(d_model,dff,dropout)
        decode_block=decoder_block(d_model,decoder_self_attention,decoder_cross_attention,decoder_feed_forward_block,dropout)
        decoder_blocks.append(decode_block)

    encode=encoder(d_model,nn.ModuleList(encoder_blocks))
    decode=decoder(d_model,nn.ModuleList(decoder_blocks))

    projecter=projection_layer(d_model,tgt_vocab_size)

    transform=transformer(encode,decode,src_embed,tgt_embed,src_pos,tgt_pos,projecter)

    for p in transform.parameters():
        if p.dim()>1:
            nn.init.xavier_uniform_(p)

    return transform




