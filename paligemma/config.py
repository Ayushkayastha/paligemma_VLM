from .language import GemmaConfig
from .vision import SiglipVisionConfig


class PaliGemmaConfig:
    def __init__(
            self,
            vision_config=None, # it is the config of the ViT
            text_config=None, # it is the config of the decoder llm 
            ignore_text=-100, # we won't be using it druing inferecne but only for training 
            image_token_index=256000, # means <image> token has token_id of 256000
            vocab_size=257152, # vocabulary size 
            projection_dim=2048, # dim in which img is projected by LL
            hidden_dim=2048, # dim in which llm/decoder understands things
            pad_token_id=None, # we use no padding
            **kwargs,
        ):
        super().__init__()
        self.vision_config=vision_config
        self.text_config=text_config
        self.ignore_text=ignore_text
        self.image_token_index=image_token_index
        self.vocab_size=vocab_size
        self.projection_dim=projection_dim
        self.hidden_dim=hidden_dim
        self.is_encoder_decoder=False # some stuff hugging face needs
        self.pad_token_id=pad_token_id

        self.vision_config=SiglipVisionConfig(**vision_config)
        self.text_config=GemmaConfig(**text_config,pad_token_id=pad_token_id)

        self.vocab_size=self.text_config.vocab_size
        self.text_config.num_image_tokens = (self.vision_config.image_size // self.vision_config.patch_size) ** 2
        self.vision_config.projection_dim = projection_dim
