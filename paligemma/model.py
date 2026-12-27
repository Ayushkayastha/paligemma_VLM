'''
Study order of this file is as follows
1. PaliGemmaForConditionalGeneration class
2. PaliGemmaConfig class
3. GemmaConfig class
4. 
5. 
6. 
7. 
8. 
'''
from typing import Optional, Tuple

import torch
from torch import nn

from .config import PaliGemmaConfig
from .language import GemmaForCausalLM, KVCache
from .vision import SiglipVisionModel


class PaliGemmaMultiModalProjector(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.linear = nn.Linear(config.vision_config.hidden_size, config.vision_config.projection_dim, bias=True)

    def forward(self, image_features):
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Projection_Dim]
        hidden_states = self.linear(image_features)
        return hidden_states


class PaliGemmaForConditionalGeneration(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config=config
        self.vision_tower=SiglipVisionModel(config.vision_config)
        self.multi_modal_projector=PaliGemmaMultiModalProjector(config) # basically a projection layer form img to txt
        self.vocab_size=config.vocab_size

        language_model=GemmaForCausalLM(config.text_config)
        self.language_model=language_model

        self.pad_token_id=self.config.pad_token_id if self.config.pad_token_id is not None else -1

    def tie_weights(self):
        return self.language_model.tie_weights()

    def _merge_input_ids_with_image_features(
            self,
            image_features: torch.Tensor, 
            inputs_embeds: torch.Tensor, 
            input_ids: torch.Tensor, 
            attention_mask: torch.Tensor, 
            kv_cache: Optional[KVCache] = None
        ):
        _, _, embed_dim=image_features.shape
        batch_size, sequence_length = input_ids.shape

        #shape of the image_feature is. [batch_size, seq_len, hidden_size] like in sqrt(d_k) we scale here too
        scaled_image_features= image_features / (self.config.hidden_dim**0.5)

        # now to combine text and image first make an empty tensor and create mask which detects which is padding which is text and image using input_ids
        final_embedding = torch.zeros(batch_size, sequence_length, embed_dim, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        # Shape: [Batch_Size, Seq_Len]. True for text tokens
        text_mask = (input_ids != self.config.image_token_index) & (input_ids != self.pad_token_id)
        # Shape: [Batch_Size, Seq_Len]. True for image tokens
        image_mask = input_ids == self.config.image_token_index
        # Shape: [Batch_Size, Seq_Len]. True for padding tokens
        pad_mask = input_ids == self.pad_token_id

        # We need to expand the masks to the embedding dimension otherwise we can't use them in torch.where
        text_mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        pad_mask_expanded = pad_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        image_mask_expanded = image_mask.unsqueeze(-1).expand(-1, -1, embed_dim)

        # Add the text embeddings
        final_embedding = torch.where(text_mask_expanded, inputs_embeds, final_embedding)
        # Insert image embeddings. We can't use torch.where because the sequence length of scaled_image_features is not equal to the sequence length of the final embedding
        final_embedding = final_embedding.masked_scatter(image_mask_expanded, scaled_image_features)
        # Zero out padding tokens
        final_embedding = torch.where(pad_mask_expanded, torch.zeros_like(final_embedding), final_embedding)

        # Creating Attention mask 

        dtype, device= inputs_embeds.dtype, inputs_embeds.device # embedding data type and where the embedding is stored cpu,mps,cuda
        min_dtype = torch.finfo(dtype).min # min value that can be represented by dtype to use in attention mask inplace of -inf we use it
        q_len=inputs_embeds.shape[1] # inputs_embeds -> [Batach_size, Seq_len, Hidden_state]

        if kv_cache is None or kv_cache.num_items()==0:
            # Do not mask any token, because we're in the prefill phase we create 0 value matrix as it is additive attention mask.
            # This only works when we have no padding so this when we prefill a whole prompt like 'i like coffee' we prefill whole if 1 word is 1 token
            # we create attention mask of 3*3 
            causal_mask=torch.full(
                (batch_size,q_len,q_len),
                fill_value=0,
                dtype=dtype,
                device=device
            )
        else:
            assert q_len==1 # why as after prefill our job is decoding so when we move from prefill to decoding stage we will be only dealing
            # with what the next token will be based on the current predicted token which is query so it will always be 1 

            # as we are generating mask for new token we need length that has all the previous token plus the current one 
            kv_len = kv_cache.num_items()+q_len
            # This only works when we have no padding
            causal_mask = torch.full(
                (batch_size, q_len, kv_len),
                fill_value=0, 
                dtype=dtype, 
                device=device
            )

        # now this mask needs to be spread across multiple heads so we add another dim for heads 
        # [Batch_Size, Q_Len, KV_Len] -> [Batch_Size, Num_Heads_Q, Q_Len, KV_Len]
        causal_mask=causal_mask.unsqueeze(1)

        # gemma uses RoPE for that we need to know position of each token so that we can rotate it  below gives position of the new token 
        if kv_cache is not None and kv_cache.num_items()>0:
            position_ids = attention_mask.cumsum(-1)[:, -1] #[seq_len] but RoPE expects [Batch_Size, Seq_Len]
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
        else:
            # Create a position_ids based on the size of the attention_mask
            # For masked tokens, use the number 1 as position.
            position_ids = (attention_mask.cumsum(-1)).masked_fill_((attention_mask == 0), 1).to(device)

        return final_embedding, causal_mask, position_ids


    def forward(
            self,
            input_ids: torch.LongTensor = None,
            pixel_values: torch.FloatTensor=None,
            attention_mask: Optional[torch.Tensor]=None,
            kv_cache: Optional[KVCache]=None,
    )-> Tuple:
        assert torch.all(attention_mask==1), "The input cannot be padded"

        # 1. we will get the embedding vector form the input token ids which has the dummy image placeholder
        # inputs_embeds -> [Batach_size, Seq_len, Hidden_state]
        inputs_embeds= self.language_model.get_input_embeddings()(input_ids)

        # 2. we will process the pixel values and get contextualized embedding then send it to projection layer to project into text space
        # [Batch_Size, Channels, Height, Width] -> [Batch_size, Num_patches, Embed_dim]
        selected_image_feature = self.vision_tower(pixel_values.to(inputs_embeds.dtype))
        # [Batch_size, Num_patches, Embed_dim] -> [Batch_size, Num_patches, Embed_dim]
        image_features= self.multi_modal_projector(selected_image_feature)

        # 3. we now will replace the dummy image placeholder in inputs_embeds with image_features
        inputs_embeds, attention_mask, position_ids = self._merge_input_ids_with_image_features(image_features, inputs_embeds, input_ids, attention_mask, kv_cache)

        # 4. we basically now send it to the llm at this point 
        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            kv_cache=kv_cache
        )

        return outputs
