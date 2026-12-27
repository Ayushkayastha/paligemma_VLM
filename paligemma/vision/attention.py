import torch
import torch.nn as nn

from .config import SiglipVisionConfig


class SiglipAttention(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config=config
        self.embed_dim=config.hidden_size
        self.num_heads=config.num_attention_heads
        self.head_dim=self.embed_dim // self.num_heads # dimension of each attention head
        self.scale=self.head_dim**-0.5 #it is just root over d_k 
        self.dropout=config.attention_dropout

        self.q_proj=nn.Linear(self.embed_dim,self.embed_dim)
        self.k_proj=nn.Linear(self.embed_dim,self.embed_dim)
        self.v_proj=nn.Linear(self.embed_dim,self.embed_dim)
        self.out_proj=nn.Linear(self.embed_dim,self.embed_dim)

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states ->[Batch_Size, Num_Patches, Embed_Dim] 
        batch_size, seq_len, _ = hidden_states.size()

        # query_states ->[Batch_Size, Num_Patches, Embed_Dim] 
        query_states=self.q_proj(hidden_states)
        # key_states ->[Batch_Size, Num_Patches, Embed_Dim] 
        key_states=self.k_proj(hidden_states)
        # value_states ->[Batch_Size, Num_Patches, Embed_Dim] 
        value_states=self.v_proj(hidden_states)

        # Now let us prepare these Q,K,V vectors to send to multi head attention layer for it we need to split the embeddings into 
        # multiple parts and then we transpose it so that whole patches can be sent at once in a seperately in terms of matrix
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Num_heads, Head_Dim] -> [Batch_Size, Num_heads, Num_Patches, Head_Dim]
        query_states=query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states=key_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states=value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Now the exciting part of calculating the attention wt for that the formula is attn = Q * K^T / sqrt(d_k)
        # here we need to transpose the key vector nut notice the Batch_Size, Num_Patches are not used in the computation 
        # only Num_heads, Head_Dim is used in actual computation so we only transpose these in calculation and for sqrt(d_k)
        # we have calculated self.scale result attn is [Batch_Size, Num_heads, Num_Patches, Num_Patches]
        attn_weights=(torch.matmul(query_states,key_states.transpose(2,3)) * self.scale)

        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        # Now we will apply softmax and multiply with value vector and apply drop out too for training but we do not use it
        attn_weights=nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights=nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        # attn_output -> [Batch_Size, Num_heads, Num_Patches, Head_Dim] 
        attn_output=torch.matmul(attn_weights, value_states)

        if attn_output.size() != (batch_size, self.num_heads, seq_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(batch_size, self.num_heads, seq_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )
        #now we change it back as we need to merge all the embeddings sent to each head so we transpose back 
        # [Batch_Size, Num_heads, Num_Patches, Head_Dim] -> [Batch_Size, Num_Patches, Num_heads, Head_Dim]
        attn_output=attn_output.transpose(1,2).contiguous()

        # Now we combine the head_dim [Batch_Size, Num_Patches, Num_heads, Head_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
        attn_output=attn_output.reshape(batch_size, seq_len, self.embed_dim)

        # we now pass it by out_proj as we want each embedding from the head not only to concat but relate with each other
        attn_output=self.out_proj(attn_output)

        return attn_output, attn_weights
