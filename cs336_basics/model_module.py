import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        """Construct a linear transformation module. This function should accept the following parameters:
        Args:
            in_features (int): final dimension of the input
            out_features (int): final dimension of the output
            device (torch.device | None, optional): Device to store the parameters on. Defaults to None.
            dtype (torch.dtype | None, optional): Data type of the parameters. Defaults to None.
        """
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory_kwargs))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, 0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor):
        return einsum(
            x,
            self.weight,
            "... i, o i -> ... o",
        )


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        """Construct an embedding module. This function should accept the following parameters:
        Args:
            num_embeddings: int Size of the vocabulary
            embedding_dim: int Dimension of the embedding vectors, i.e., dmodel
            device: torch.device | None = None Device to store the parameters on
            dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, **factory_kwargs))
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)

    def forward(self, tokens_id: torch.Tensor):
        # tokens_id: (b, seq_len)
        return self.weight[tokens_id]  # (b, seq_len, dmodel)


class RMSnorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """Construct the RMSNorm module. This function should accept the following parameters:
        Args:
            d_model: int Hidden dimension of the model
            eps: float = 1e-5 Epsilon value for numerical stability
            device: torch.device | None = None Device to store the parameters on
            dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.factory_kwargs = {"device": device, "dtype": dtype}
        self.gain = nn.Parameter(torch.empty(d_model, **self.factory_kwargs))
        self.eps = eps
        nn.init.ones_(self.gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape."""
        # Compute the RMSNorm
        in_dtype = x.dtype
        # x.to(dtype=torch.float32)
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        output = x / rms * self.gain
        return output.to(dtype=in_dtype)


class SwiGLU_Feedforward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        """_summary_

        _extended_summary_

        Args:
            d_model (int): _description_
            d_ff (int): _description_
            device (_type_, optional): _description_. Defaults to None.
            dtype (_type_, optional): _description_. Defaults to None.
        """
        super().__init__()
        self.factory_kwargs = {"device": device, "dtype": dtype}
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x):
        # # x: (..., d_model)
        # a = einsum(
        #     x, self.w1.weight, "... d_model, d_ff d_model -> ... d_ff"
        # )  # The d_ff = hidden dim, and d_model is input dim
        # b = einsum(x, self.w3.weight, "... d_model, d_ff d_model -> ... d_ff")
        # swish_a = a * torch.sigmoid(a)
        # hidden = swish_a * b  # (… , d_ff)
        # out = einsum(hidden, self.w2.weight, "... d_ff, d_model d_ff -> ... d_model")
        # # The d_model here is output dim
        # return out
        a = self.w1(x)  # (..., d_ff)
        b = self.w3(x)  # (..., d_ff)
        hidden = (a * torch.sigmoid(a)) * b
        out = self.w2(hidden)  # (..., d_model)
        return out


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        """
            Construct the RoPE module and create buffers if needed.
        Args:
            theta (float): float Θ value for the RoPE
            d_k (int): int dimension of query and key vectors
            max_seq_len (int): int Maximum sequence length that will be inputted
            device: torch.device | None = None Device to store the buffer on'''
        """
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError("d_k must be even for RoPE")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        # freqs = 1 / θ^(2i/d_k)
        freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))  # shape: [d_k//2]
        # positions [max_seq_len, d_k//2]
        positions = torch.arange(max_seq_len, device=device)
        sinusoids = einsum(
            positions,
            freqs,
            "pos, i -> pos i",
        )  # shape: [max_seq_len, d_k//2]

        self.register_buffer("cos_cache", sinusoids.cos(), persistent=False)
        self.register_buffer("sin_cache", sinusoids.sin(), persistent=False)

    def _apply_rope(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        if x.dim() == 4:
            if cos.dim() == 3:  # [B,S,D/2] -> [B,1,S,D/2]
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            elif cos.dim() == 2:  # [S,D/2] -> [1,1,S,D/2]
                cos = cos.unsqueeze(0).unsqueeze(0)

        x_even, x_odd = x[..., 0::2], x[..., 1::2]
        x_rot = torch.stack((
            x_even * cos - x_odd * sin,
            x_even * sin + x_odd * cos,
        ),
            dim=-1,
        ).flatten(-2)
        return x_rot

    def forward(self, in_query_or_key: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        return self._apply_rope(in_query_or_key, token_positions) # TO PASS THE TEST

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, token_positions: torch.Tensor):
        return self._apply_rope(q, token_positions), self._apply_rope(k, token_positions) # FOR MHAT


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        causal: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.causal = causal

        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.o_proj = Linear(d_model, d_model, device, dtype)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        rope: RoPE | None = None,
        token_positions: torch.Tensor | None = None,
    ):
        """
        x: (batch, seq, d_model)
        """
        B, S, _ = x.shape
        # 1. Q K V projection
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        # 2. reshape to heads
        Q = rearrange(Q, "b s (h d) -> b h s d", h=self.num_heads)
        K = rearrange(K, "b s (h d) -> b h s d", h=self.num_heads)
        V = rearrange(V, "b s (h d) -> b h s d", h=self.num_heads)
        # 3. RoPE rotation
        if rope is not None and token_positions is not None:
            Q, K = rope.apply_rotary(Q, K, token_positions)
        # 4. attention mask
        if mask is None and self.causal:
            mask = torch.tril(torch.ones(S, S, device=x.device, dtype=torch.bool))
        # 5. scaled dot-product attention
        out = scaled_dot_product_attention(q=Q, k=K, v=V, mask=mask)
        # 6. combine heads
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.o_proj(out)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute the softmax of the input tensor along the specified dimension.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int, optional): Dimension along which to compute the softmax. Defaults to -1.

    Returns:
        torch.Tensor: Tensor after applying softmax.
    """
    max_x = torch.max(x, dim=dim, keepdim=True).values
    exp_x = torch.exp(x - max_x)
    sum_exp_x = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / sum_exp_x


def softmax_pytorch(x, dim):
    return nn.Softmax(dim=dim)(x)


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Implement the dot product attention.
    Args:
        k (torch.Tensor): shape: batch_size, ..., key_len, d_k
        v (torch.Tensor): shape: batch_size, ..., value_len, d_v
        q (torch.Tensor): shape: batch_size, ..., query_len, d_k
        mask (torch.Tensor): shape: query_len, key_len
    Returns:
        torch.Tensor: shape (batch_size, ..., query_len, d_v)
    """
    # q,k,v must be (B, heads, seq, dim)
    d_k = q.shape[-1]
    logits = einsum(q, k, "... q d, ... k d -> ... q k") / math.sqrt(d_k)
    if mask is not None:
        logits = logits.masked_fill(mask == 0, float("-inf"))
    attn = softmax(logits, dim=-1)
    out = einsum(attn, v, "... q k, ... k d -> ... q d")
    return out


def make_causal_mask(seq_len, device):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def scaled_dot_product_attention_pytorch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False if mask is not None else True
    )


class Transformer_Block(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, rope=None, causal=True):
        """
        Multihead_self_attention block with swiglu_ffn block. Using the pre-norm partern.
        Args:
            d_model (int): Dimensionality of the feedforward input and output.
            num_heads (int): Number of heads to use in multi-headed attention.
            d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
            rope (RoPE, optional): Rotary positional embedding module. Defaults to None.
            causal (bool, optional): Whether to apply a causal mask. Defaults to True.
        """
        # 为了解耦合，这里选择传入 rope 和 causal 来进行 旋转位置编码 和 mask.
        super().__init__()
        self.norm1 = RMSnorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, causal=causal)
        self.rope = rope
        self.norm2 = RMSnorm(d_model)
        self.ffn = SwiGLU_Feedforward(d_model, d_ff)

    def forward(self, x, token_positions=None, mask=None):
        batch_size, seq_len, _ = x.shape
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        x = x + self.attn(
            self.norm1(x),
            mask=mask,
            rope=self.rope,
            token_positions=token_positions,
        )
        x = x + self.ffn(self.norm2(x))
        return x


class Transformer_LM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
    ):
        """
        input token_ids               # (B, S)
            ↓
            token_embeddings              # (B, S, d_model)
            ↓
            N x Transformer_Block
                ├── RMSNorm
                ├── MultiHeadSelfAttention (+ RoPE)
                ├── Residual
                ├── RMSNorm
                ├── SwiGLU FFN
                ├── Residual
            ↓
            ln_final                      # RMSNorm
            ↓
            lm_head linear                # (B, S, vocab_size)
            ↓
            logits                        # next token distribution

        Args:
            vocab_size (int): _description_
            context_length (int): _description_
            d_model (int): _description_
            num_layers (int): _description_
            num_heads (int): _description_
            d_ff (int): _description_
            rope_theta (float): _description_
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        # 1. token embedding
        self.token_embeddings = Embedding(vocab_size, d_model)
        # 2. build RoPE (all layers share)
        self.rope = RoPE(
            theta=rope_theta,
            d_k=d_model // num_heads,
            max_seq_len=context_length,
        )
        # 3. transformer layers
        self.layers = nn.ModuleList([
            Transformer_Block(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                rope=self.rope,
                causal=True,
            )
            for _ in range(num_layers)
        ])
        # 4. final RMSNorm
        self.ln_final = RMSnorm(d_model)
        # 5. lm_head
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids):
        """
        Args:
            token_ids: (batch, seq_len)  int32/long
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        B, S = token_ids.shape
        device = token_ids.device
        # --- 1) embedding ---
        x = self.token_embeddings(token_ids)
        # --- 2) generate token positions ---
        pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
        # --- 3) transformer blocks ---
        for Transformer_block in self.layers:
            x = Transformer_block(x, token_positions=pos)
        # --- 4) final RMSNorm ---
        x = self.ln_final(x)
        # --- 5) lm head ---
        logits = self.lm_head(x)  # (B, S, vocab)
        return logits


def build_model(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
) -> Transformer_LM:
    return Transformer_LM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
    )
