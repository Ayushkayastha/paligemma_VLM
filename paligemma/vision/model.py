'''
Study order of this file is as follows
1. SiglipVisionConfig class 
2. SiglipVisionModel class 
3. SiglipVisionTransformer class 
4. SiglipVisionEmbeddings class 
5. SiglipEncoderLayer class
6. SiglipMLP class
7. SiglipAttention class
8. SiglipEncoder class
'''
import torch
import torch.nn as nn

from .config import SiglipVisionConfig
from .embeddings import SiglipVisionEmbeddings
from .encoder import SiglipEncoder


class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config=config
        embed_dim=config.hidden_size

        self.embeddings=SiglipVisionEmbeddings(config)
        self.encoder=SiglipEncoder(config)
        self.post_layernorm=nn.LayerNorm(embed_dim,eps=config.layer_norm_eps)

    def forward(self, pixel_values:torch.Tensor)-> torch.Tensor:
        # [Batch_Size, Channels, Img_Height, Img_Width] -> [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states=self.embeddings(pixel_values) # we are taking image using convolution and img flatteing and then pos embedding 
        #learned param not sinosudial func

        last_hidden_state=self.encoder(hidden_states) # we send it to the encoder block of transformer

        last_hidden_state=self.post_layernorm(last_hidden_state) # we do normalization like in transformer block

        return last_hidden_state


class SiglipVisionModel(nn.Module):

    def __init__(self, config: SiglipVisionConfig):
        
        super().__init__()
        self.config=config
        self.vision_model=SiglipVisionTransformer(config)

    def forward(self, pixel_values)-> tuple:
        # [Batch_Size, Channels, Img_Height, Img_Width] -> [Batch_Size, Num_Patches, Embed_Dim]
        return self.vision_model(pixel_values=pixel_values)
