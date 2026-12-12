"""Optimiseurs en NumPy pur : SGD, SGD+Momentum, RMSprop et Adam."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


class BaseOptimizer:
    """Interface commune pour les optimiseurs."""

    def __init__(self, lr: float) -> None:
        self.lr = float(lr)

    def step(
        self,
        params: List[np.ndarray],
        grads: List[np.ndarray],
    ) -> None:
        raise NotImplementedError


class SGD(BaseOptimizer):
    """Descente de gradient stochastique avec momentum optionnel."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(lr)
        self.momentum = float(momentum)
        self._velocities: Dict[int, np.ndarray] = {}

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        for idx, (p, g) in enumerate(zip(params, grads)):
            if self.momentum > 0.0:
                v = self._velocities.get(idx)
                if v is None:
                    v = np.zeros_like(p, dtype=np.float64)
                v = self.momentum * v + g
                self._velocities[idx] = v
                p -= self.lr * v
            else:
                p -= self.lr * g


class RMSprop(BaseOptimizer):
    """Optimiseur RMSprop."""

    def __init__(self, lr: float = 0.001, rho: float = 0.9, eps: float = 1e-8) -> None:
        super().__init__(lr)
        self.rho = float(rho)
        self.eps = float(eps)
        self._sq_avg: Dict[int, np.ndarray] = {}

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        for idx, (p, g) in enumerate(zip(params, grads)):
            s = self._sq_avg.get(idx)
            if s is None:
                s = np.zeros_like(p, dtype=np.float64)
            s = self.rho * s + (1.0 - self.rho) * (g * g)
            self._sq_avg[idx] = s
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam(BaseOptimizer):
    """Optimiseur Adam avec correction de biais (Kingma & Ba, 2014)."""

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self._m: Dict[int, np.ndarray] = {}
        self._v: Dict[int, np.ndarray] = {}
        self._t = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self._t += 1
        for idx, (p, g) in enumerate(zip(params, grads)):
            m = self._m.get(idx)
            v = self._v.get(idx)
            if m is None:
                m = np.zeros_like(p, dtype=np.float64)
                v = np.zeros_like(p, dtype=np.float64)
            m = self.beta1 * m + (1.0 - self.beta1) * g
            v = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            self._m[idx] = m
            self._v[idx] = v

            m_hat = m / (1.0 - self.beta1 ** self._t)
            v_hat = v / (1.0 - self.beta2 ** self._t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def create_optimizer(name: str, lr: float, **kwargs) -> BaseOptimizer:
    """Fabrique d'optimiseurs."""
    key = name.strip().lower()
    if key == "sgd":
        return SGD(lr=lr, momentum=0.0)
    if key in ("sgd_momentum", "sgd+momentum", "momentum"):
        return SGD(lr=lr, momentum=kwargs.get("momentum", 0.9))
    if key == "rmsprop":
        return RMSprop(
            lr=lr,
            rho=kwargs.get("rho", 0.9),
            eps=kwargs.get("eps", 1e-8),
        )
    if key == "adam":
        return Adam(
            lr=lr,
            beta1=kwargs.get("beta1", 0.9),
            beta2=kwargs.get("beta2", 0.999),
            eps=kwargs.get("eps", 1e-8),
        )
    raise ValueError(f"Optimiseur inconnu : {name}")
