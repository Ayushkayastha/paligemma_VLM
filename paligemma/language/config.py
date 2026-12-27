class GemmaConfig:
    def __init__(
            self,
            vocab_size, # no of tokens in our vocab
            hidden_size, # embedding size of each token
            intermediate_size, # no of neuron in the middle of FFN
            num_hidden_layers, # no of layers in transformer model
            num_attention_heads, # attention head no for query 
            num_key_value_heads, # attention head no for key and value
            head_dim=256, # dim of a singel head duh
            max_position_embeddings=8192, # maximum no of position our model has been trained on
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            attention_bias=False, # bias param in attention QKV is off
            attention_dropout=0.0,
            pad_token_id=None,
            **kwargs,
        ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id
