import torch
import torch.nn as nn

from .attention import SiglipAttention
from .config import SiglipVisionConfig


class SiglipMLP(nn.Module): 
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config=config
        self.fc1=nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2=nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor)-> torch.Tensor:
        # sending to NN [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Intermeditate_size]
        hidden_states=self.fc1(hidden_states)
        
        # sending to an gelu activation function 
        hidden_states=nn.functional.gelu(hidden_states, approximate='tanh')

        # sending to another NN [Batch_Size, Num_Patches, Intermeditate_size] -> [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=self.fc2(hidden_states)

        return hidden_states # [Batch_Size, Num_Patches, Embed_Dim]


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embed_dim=config.hidden_size

        #below are the 3 septs of the encoder of part
        self.layer_norm1=nn.LayerNorm(self.embed_dim, eps= config.layer_norm_eps)
        self.self_attn=SiglipAttention(config)
        self.layer_norm2=nn.LayerNorm(self.embed_dim,eps=config.layer_norm_eps)
        self.mlp=SiglipMLP(config)

    def forward(self, hidden_states:torch.Tensor)->torch.Tensor:

        # this is required to later add as shown in encoder part [Batch_Size, Num_Patches, Embed_Dim]
        residual = hidden_states 

        # we normalize the input  [Batch_Size, Num_Patches, Embed_Dim] ->  [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=self.layer_norm1(hidden_states)

        # we pass the normalized value to the attention block  [Batch_Size, Num_Patches, Embed_Dim]-> [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states, _ = self.self_attn(hidden_states)

        # we now add the residual connection to the hidden states  [Batch_Size, Num_Patches, Embed_Dim]->  [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=hidden_states+residual

        # we save the new hidden state as residual to use later
        residual=hidden_states

        # we pass it to another normalization layer  [Batch_Size, Num_Patches, Embed_Dim]->  [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=self.layer_norm2(hidden_states)

        # we now send it to MLP  [Batch_Size, Num_Patches, Embed_Dim]->  [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=self.mlp(hidden_states)

        # now add the updated residual connection here  [Batch_Size, Num_Patches, Embed_Dim]->  [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states= hidden_states+residual

        return hidden_states # [Batch_Size, Num_Patches, Embed_Dim]


class SiglipEncoder(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
            super().__init__()
            self.config=config
            self.layers=nn.ModuleList(
                [SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)]
                )
            
    def forward(self, input_enbeds: torch.Tensor)-> torch.Tensor:
        # inputs_embeds: [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=input_enbeds

        for encoder_layer in self.layers:
            # we pass the input_embeds in each encoder layer one by one [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
            hidden_states=encoder_layer(hidden_states)

        return hidden_states
