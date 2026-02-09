import math
from collections.abc import Callable, Iterable
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    V = logits.size(-1)
    x = logits.reshape(-1, V)  # (N, V)
    t = targets.reshape(-1)  # (N,)

    # subtract max for stability
    m = x.max(dim=-1, keepdim=True).values  # (N, 1)
    shifted = x - m  # (N, V)

    # logsumexp = log(sum(exp(shifted))) + m
    logsumexp = shifted.exp().sum(dim=-1).log() + m.squeeze(-1)  # (N,)

    # correct class logit
    o_t = x.gather(dim=-1, index=t.unsqueeze(-1)).squeeze(-1)  # (N,)
    # l_j = -O_j + max_m + log(sum_{k}^{V}(exp(o_k - m)))

    # 朴素实现:
    # 对于一个概率矩阵（行概率和为 1 ）（ N，V） 的矩阵，我们知道每一行的答案矩阵 （N，）
    # 我们 提取其中对应index下的概率（利用答案来），然后计算交叉熵，在每一行里面。

    # 优化溢出问题:
    # 有 N 个样本的 logits（N,V），targets（N,）。对第 j 个样本，loss 是 -\log \text{softmax}(O_j)[t_j]，实现上等价于 -O_{j,t_j} + \log\sum_k e^{O_{j,k}}，
    # 对 j 求平均.
    return (-o_t + logsumexp).mean()


class AdamW(optim.Optimizer):
    """
    AdamW (decoupled weight decay) optimizer.

    Args:
        params: Iterable of parameters or dicts defining parameter groups.
        lr: learning rate (alpha)
        betas: (beta1, beta2)
        eps: epsilon for numerical stability
        weight_decay: lambda (decoupled)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        """
        Performs a single optimization step.
        Args:
        Returns:
            loss if closure is provided, else None.
        """
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            wd: float = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                # State initialization
                if len(state) == 0:  # state is empty
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                t: int = state["t"] + 1
                m: torch.Tensor = state["m"]
                v: torch.Tensor = state[
                    "v"
                ]  # share the same memory in state, so that we can update in-place without creating new tensors.

                # m <- beta1*m + (1-beta1)*g
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                # 直接在已有的 m、v 缓冲区里改，没有这些中间大张量;省显存、少内存带宽、少 allocator 压力.
                # v <- beta2*v + (1-beta2)*g^2
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # Bias correction
                m_hat = m / (1.0 - beta1**t)
                v_hat = v / (1.0 - beta2**t)

                # Parameter update: theta <- theta - lr * m_hat/(sqrt(v_hat)+eps)
                denom = v_hat.sqrt().add_(eps)
                p.addcdiv_(m_hat, denom, value=-lr)

                # Decoupled weight decay: theta <- theta - lr*wd*theta
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)
                state["t"] = t
        return loss


def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    Returns the learning rate at iteration it according to a cosine schedule with warmup.
    """
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    elif it > cosine_cycle_iters:
        return min_learning_rate
    else:
        return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (
            1 + math.cos(math.pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters))
        )


@torch.no_grad()
def gradient_clipping(params: Iterable[torch.nn.Parameter], max_l2_norm: float, epsilon: float = 1e-6) -> None:
    """
    Clips the gradients of the given parameters to have a maximum norm of max_norm.
    """
    params = list(params)
    norm = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None))
    if norm > max_l2_norm:
        scale = max_l2_norm / (norm + epsilon)
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
