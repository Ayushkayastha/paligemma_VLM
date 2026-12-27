import torch
import torch.nn as nn

from .config import SiglipVisionConfig


class SiglipVisionEmbeddings(nn.Module):

    def __init__(self, config: SiglipVisionConfig):
    
        super().__init__()
        self.config=config
        self.embed_dim=config.hidden_size
        self.image_size=config.image_size
        self.patch_size=config.patch_size

        # after this the image will be sent to be done convolution broken down in patches and each patch will be represented
        #by out_channel no of numbers and we will have a list of vectors representing image 
        self.patch_embedding=nn.Conv2d(
            in_channels=config.num_channels, # no RGB channels
            out_channels=self.embed_dim,# meaning this conv will create this no of kernels and will represent the image feat
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding='valid', # meaning it has no padding 
        )

        self.num_patches= (self.image_size // self.patch_size) ** 2 # this will give us number of patches 
        self.num_positions= self.num_patches # meaning the no of pos vector is also requires which is same no as no of patches
        self.position_embedding= nn.Embedding(self.num_positions, self.embed_dim) # we create a learnable pos_embedding which is same 
        #size as of the patch_embeddings we get ie no of patches * dim of the patches

        # basically an list of id which is stored in buffer for easy access of position_embedding
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand((1,-1)),
            persistent=False,
        )

    def forward(self, pixel_values:torch.FloatTensor):
        _, _, height, width= pixel_values.shape #[Batch_Size, Channels, Img_Height, Img_Width] is the pixel_values

        patch_embeds = self.patch_embedding(pixel_values) 
        # we are sendding the pixel values of shape [Batch_Size, Channels, Img_Height, Img_Width] to the convolution layer 
        # then we get [Batch_Size, Embed_Dim, Num_Patches_H, Num_Patches_W] output
        # where Num_Patches_H = height // patch_size and Num_Patches_W = width // patch_size

        embeddings= patch_embeds.flatten(2)
        # we now take the above result and flatten the height and witdth of the patch dim part last 2
        # [Batch_Size, Embed_Dim, Num_Patches_H, Num_Patches_W] -> [Batch_Size, Embed_Dim, Num_Patches]

        embeddings=embeddings.transpose(1,2)
        # [Batch_Size, Embed_Dim, Num_Patches] -> [Batch_Size, Num_Patches, Embed_Dim]

        embeddings=embeddings + self.position_embedding(self.position_ids)
        # we will add positional embedding to embedding which contains embedding of all the patches and we retrive the positional_embedding
        # by the use of position_ids

        return embeddings # [Batch_Size, Num_Patches, Embed_Dim]
