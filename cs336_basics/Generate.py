import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def softmax_with_temperature(logits: torch.Tensor, temperature: float, dim: int = -1) -> torch.Tensor:
    """
    Compute the softmax of the input logits with temperature scaling.

    Args:
        logits: A tensor of shape (N, V) containing the unnormalized log probabilities for N samples and V classes.
        temperature: A positive float that controls the sharpness of the output distribution. Higher values produce softer distributions.
        dim: The dimension along which to apply the softmax. Default is -1 (the last dimension).
    Returns:
        A tensor of shape (N, V) containing the softmax probabilities for each class.
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled_logits = logits / temperature
    probs = torch.nn.functional.softmax(scaled_logits, dim=dim)
    return probs


def top_p_sampling(probs: torch.Tensor, p: float) -> torch.Tensor:
    """
    Perform top-p (nucleus) sampling on the input probabilities.

    Args:
        probs: A tensor of shape (N, V) containing the normalized probabilities for N samples and V vocabsize.
        p: A float in the range (0, 1] that specifies the cumulative probability threshold for selecting vocab.
    Returns:
        A tensor of shape (N, V) containing the probabilities for the selected vocab, with the rest set to zero.
    """
    if not (0 < p <= 1):
        raise ValueError(f"p must be in the range (0, 1], got {p}")
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative_probs <= p
    mask[..., 0] = True
    filtered_sorted_probs = sorted_probs * mask.float()  # Transform the boolean mask to float for multiplication
    filtered_probs = torch.zeros_like(probs)
    filtered_probs.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_probs)
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)
    return filtered_probs


def decode(
    model: nn.Module,
    prompt_tokens: torch.Tensor,
    max_length: int,
    temperature: float,
    top_p: float,
    eos_token_id: int,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Generate text autoregressively from a prompt.

    Args:
        model: Trained TransformerLM
        prompt_tokens: Initial prompt [batch_size, seq_len]
        max_length: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold (None to disable)
        eos_token_id: End-of-sequence token for early stopping
        device: Device to run on

    Returns:
        Generated sequence [batch_size, seq_len + num_generated]
    """
    model.eval()
    batch_size, seq_len = prompt_tokens.shape
    generated_tokens = prompt_tokens.to(device)
    with torch.no_grad():
        for _ in range(max_length):
            logits = model(generated_tokens)[:, -1, :]
            probs = softmax_with_temperature(logits, temperature)
            if top_p is not None:
                probs = top_p_sampling(probs, top_p)
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens = torch.cat((generated_tokens, next_token), dim=1) 
            # iteratively append the generated token to the input for the next step
            # prompts1 : I; generated1 : am a student. 
            # prompts2 : I am; generated2 : a student.
            # prompts3 : I am a; generated3 : student.
            # prompts4 : I am a student; generated4 : .
            # 直到生成了 max_length 个 token，或者生成了 eos_token_id 就停止。
            if (next_token == eos_token_id).any():
                break
    return generated_tokens
