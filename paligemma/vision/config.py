class SiglipVisionConfig:

    def __init__(
        self,
        hidden_size=768, # size of embedding vector of the ViT
        intermediate_size=3072, # size of the FFN 
        num_hidden_layers=12, # number of layers of encoder 
        num_attention_heads=12, # no of attention heads
        num_channels=3, # color channels RGB
        image_size=224, # dimenstion of the image 224*224
        patch_size=16, # duh size of patch 
        layer_norm_eps=1e-6, # we will see later 
        attention_dropout=0.0, # drop out layer we wont use it 
        num_image_tokens: int = None, # number of image embedding we will get for 1 image
        **kwargs
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.num_image_tokens = num_image_tokens
