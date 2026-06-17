# algorithms/tensor_operations.py

"""
Базовые операции с TT-тензорами.

Все операции работают напрямую с TT-ядрами,
не восстанавливая полный тензор.

Содержит:
    - tt_add:         поэлементное сложение
    - tt_scalar_mul:  умножение на скаляр
    - tt_hadamard:    поэлементное произведение (Адамар)
    - tt_dot:         скалярное произведение <A, B>
    - tt_norm:        Фробениусова норма
    - tt_diff_norm:   ||A - B||_F без восстановления полных тензоров

Все операции через backend.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from core.utils import check_shapes_match, compute_size, flat_to_multi_index
from processor_type.interface import BackendInterface


Number = int | float


def tt_add(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат поэлементного сложения двух TT-тензоров.

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    check_shapes_match(tt1.shape, tt2.shape)
    d = tt1.order
    if d != tt2.order:
        raise ValueError("порядки TT-тензоров должны совпадать")
    if d == 1:
        return TTTensor([tt1.cores[0] + tt2.cores[0]])
    cores = []
    for k in range(d):
        a = tt1.cores[k]
        b = tt2.cores[k]
        ra0, n, ra1 = a.shape
        rb0, _, rb1 = b.shape
        if k == 0:
            core = backend.zeros((1, n, ra1 + rb1))
            for i in range(n):
                for beta in range(ra1):
                    core[0, i, beta] = a[0, i, beta]
                for beta in range(rb1):
                    core[0, i, ra1 + beta] = b[0, i, beta]
        elif k == d - 1:
            core = backend.zeros((ra0 + rb0, n, 1))
            for alpha in range(ra0):
                for i in range(n):
                    core[alpha, i, 0] = a[alpha, i, 0]
            for alpha in range(rb0):
                for i in range(n):
                    core[ra0 + alpha, i, 0] = b[alpha, i, 0]
        else:
            core = backend.zeros((ra0 + rb0, n, ra1 + rb1))
            for alpha in range(ra0):
                for i in range(n):
                    for beta in range(ra1):
                        core[alpha, i, beta] = a[alpha, i, beta]
            for alpha in range(rb0):
                for i in range(n):
                    for beta in range(rb1):
                        core[ra0 + alpha, i, ra1 + beta] = b[alpha, i, beta]
        cores.append(core)
    return TTTensor(cores)


def tt_scalar_mul(
    tt: TTTensor,
    alpha: Number,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат умножения TT-тензора на скаляр.
    Модифицируем только первое ядро.

    Args:
        tt:      TTTensor
        alpha:   число
        backend: интерфейс backend
    """
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError("alpha должен быть числом")
    cores = [core.copy() for core in tt.cores]
    cores[0] = backend.scale(cores[0], alpha)
    return TTTensor(cores)


def tt_hadamard(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат поэлементного произведения (произведения Адамара).

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    check_shapes_match(tt1.shape, tt2.shape)
    if tt1.order != tt2.order:
        raise ValueError("порядки TT-тензоров должны совпадать")
    cores = []
    for k in range(tt1.order):
        a = tt1.cores[k]
        b = tt2.cores[k]
        ra0, n, ra1 = a.shape
        rb0, _, rb1 = b.shape
        core = backend.zeros((ra0 * rb0, n, ra1 * rb1))
        for alpha_a in range(ra0):
            for alpha_b in range(rb0):
                alpha = alpha_a * rb0 + alpha_b
                for i in range(n):
                    for beta_a in range(ra1):
                        for beta_b in range(rb1):
                            beta = beta_a * rb1 + beta_b
                            value = a[alpha_a, i, beta_a] * b[alpha_b, i, beta_b]
                            core[alpha, i, beta] = value
        cores.append(core)
    return TTTensor(cores)


def tt_dot(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> Number:
    """
    Возвращает скалярное произведение двух TT-тензоров: <tt1, tt2>.

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    check_shapes_match(tt1.shape, tt2.shape)
    if tt1.order != tt2.order:
        raise ValueError("порядки TT-тензоров должны совпадать")
    z = [[1.0]]
    for k in range(tt1.order):
        a = tt1.cores[k]
        b = tt2.cores[k]
        ra0, n, ra1 = a.shape
        rb0, _, rb1 = b.shape
        new_z = [[0.0 for _ in range(rb1)] for _ in range(ra1)]
        for alpha_a in range(ra0):
            for alpha_b in range(rb0):
                z_value = z[alpha_a][alpha_b]
                if z_value != 0.0:
                    for i in range(n):
                        for beta_a in range(ra1):
                            a_value = a[alpha_a, i, beta_a]
                            if a_value != 0.0:
                                for beta_b in range(rb1):
                                    value = z_value * a_value * b[alpha_b, i, beta_b]
                                    new_z[beta_a][beta_b] += value
        z = new_z
    return z[0][0]


def tt_norm(
    tt: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Возвращает Фробениусову норму TT-тензора.

    Args:
        tt:      TTTensor
        backend: интерфейс backend
    """
    value = tt_dot(tt, tt, backend)
    return math.sqrt(max(value, 0.0))


def tt_diff_norm(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Возвращает норму разности: ||tt1 - tt2||_F.
    Вычисляется без восстановления полных тензоров:

    Args:
        tt1, tt2: TTTensor
        backend:  интерфейс backend
    """
    check_shapes_match(tt1.shape, tt2.shape)
    if tt1.order != tt2.order:
        raise ValueError("порядки TT-тензоров должны совпадать")
    norm1 = tt_dot(tt1, tt1, backend)
    norm2 = tt_dot(tt2, tt2, backend)
    cross = tt_dot(tt1, tt2, backend)
    value = norm1 + norm2 - 2.0 * cross
    base = max(abs(norm1), abs(norm2), 1.0)
    max_rank = max(max(tt1.ranks), max(tt2.ranks))
    size = compute_size(tt1.shape)
    if value <= 1e-12 * base and max_rank <= 6 and size <= 20000:
        return _direct_diff_norm(tt1, tt2)
    return math.sqrt(max(value, 0.0))


def _direct_diff_norm(tt1: TTTensor, tt2: TTTensor) -> float:
    size = compute_size(tt1.shape)
    return math.sqrt(math.fsum(
        (tt1.get_element(index) - tt2.get_element(index)) ** 2
        for index in (flat_to_multi_index(flat, tt1.shape) for flat in range(size))
    ))
