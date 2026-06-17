# algorithms/tt_round.py

"""
TT-округление.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface
from algorithms.canonical_form import right_canonicalize


def tt_round(
    tt: TTTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор с уменьшенными рангами

    Args:
        tt:       исходный тензор
        backend:  интерфейс backend
        max_rank: максимальный TT-ранг (None = без ограничения)
        eps:      относительная точность усечения
    """
    if max_rank is not None and (type(max_rank) is not int or max_rank <= 0):
        raise ValueError("max_rank должен быть положительным целым числом или None")
    if eps < 0:
        raise ValueError("eps должен быть неотрицательным")
    if tt.order == 1:
        return tt.copy()
    current = right_canonicalize(tt, backend)
    cores = [core.copy() for core in current.cores]
    norm_first = cores[0].norm()
    if norm_first > 1e-30:
        delta = eps * norm_first / math.sqrt(tt.order - 1)
    else:
        delta = 0.0
    for k in range(tt.order - 1):
        core = cores[k]
        r_left, n_k, r_right = core.shape
        matrix = core.reshape((r_left * n_k, r_right))
        u, s, vt = backend.svd(matrix, full_matrices=False)
        rank = _compute_rank(s, delta, max_rank)
        u = _truncate_columns(u, rank, backend)
        s = _truncate_vector(s, rank, backend)
        vt = _truncate_rows(vt, rank, backend)
        transfer = _multiply_diag_matrix(s, vt, rank, backend)
        cores[k] = u.reshape((r_left, n_k, rank))
        next_core = cores[k + 1]
        _, n_next, r_next = next_core.shape
        new_next = backend.zeros((rank, n_next, r_next))
        for beta in range(rank):
            for i_next in range(n_next):
                for gamma in range(r_next):
                    value = 0.0
                    for alpha in range(r_right):
                        value += transfer[beta, alpha] * next_core[alpha, i_next, gamma]
                    new_next[beta, i_next, gamma] = value
        cores[k + 1] = new_next
    return TTTensor(cores)


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _compute_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Возвращает int ранг усечения по вектору сингулярных значений.

    Args:
        S:        одномерный тензор формы (k,) — сингулярные значения
                  в порядке убывания
        delta:    абсолютный порог усечения (0 — без усечения по delta)
        max_rank: максимально допустимый ранг (None = без ограничения)
    """
    if S.ndim != 1:
        raise ValueError("S должен быть одномерным тензором")
    if S.size == 0:
        raise ValueError("S не должен быть пустым")
    if max_rank is not None and (type(max_rank) is not int or max_rank <= 0):
        raise ValueError("max_rank должен быть положительным целым числом или None")
    values = [abs(value) for value in S.data]
    threshold = max(1e-12, 1e-8 * values[0])
    rank = 0
    for value in values:
        if value > threshold:
            rank += 1
    rank = max(1, min(rank, S.size))
    if delta > 0:
        tail = 0.0
        while rank > 1:
            candidate_tail = tail + values[rank - 1] * values[rank - 1]
            if candidate_tail <= delta * delta:
                tail = candidate_tail
                rank -= 1
            else:
                break
    if max_rank is not None:
        rank = min(rank, max_rank)
    return max(1, min(rank, S.size))


def _truncate_columns(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает матрицу, составленную из первых rank столбцов исходной матрицы.

    Args:
        matrix:  двумерный тензор формы (m, n)
        rank:    число сохраняемых столбцов
        backend: интерфейс backend
    """
    if matrix.ndim != 2:
        raise ValueError("matrix должен быть двумерным")
    m, n = matrix.shape
    if rank < 1 or rank > n:
        raise ValueError("rank вне диапазона")
    result = backend.zeros((m, rank))
    for i in range(m):
        for j in range(rank):
            result[i, j] = matrix[i, j]
    return result


def _truncate_rows(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает матрицу, составленную из первых rank строк исходной матрицы.

    Args:
        matrix:  двумерный тензор формы (k, n)
        rank:    число сохраняемых строк
        backend: интерфейс backend
    """
    if matrix.ndim != 2:
        raise ValueError("matrix должен быть двумерным")
    m, n = matrix.shape
    if rank < 1 or rank > m:
        raise ValueError("rank вне диапазона")
    result = backend.zeros((rank, n))
    for i in range(rank):
        for j in range(n):
            result[i, j] = matrix[i, j]
    return result


def _truncate_vector(
    vector: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает вектор, состоящий из первых rank элементов исходного вектора.

    Args:
        vector:  одномерный тензор формы (k,)
        rank:    число сохраняемых элементов
        backend: интерфейс backend
    """
    if vector.ndim != 1:
        raise ValueError("vector должен быть одномерным")
    if rank < 1 or rank > vector.shape[0]:
        raise ValueError("rank вне диапазона")
    return DenseTensor((rank,), data=vector.data[:rank])


def _multiply_diag_matrix(
    diag_vec: DenseTensor,
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает произведение диагональной матрицы на обычную матрицу:
        diag(diag_vec) @ matrix

    Args:
        diag_vec: одномерный тензор формы (rank,), содержащий диагональные элементы
        matrix:   двумерный тензор формы (rank, n)
        rank:     число строк матрицы и длина диагонального вектора
        backend:  интерфейс backend
    """
    if diag_vec.ndim != 1 or matrix.ndim != 2:
        raise ValueError("некорректные размерности")
    if rank < 1 or diag_vec.shape[0] < rank or matrix.shape[0] < rank:
        raise ValueError("rank вне диапазона")
    n = matrix.shape[1]
    result = backend.zeros((rank, n))
    for i in range(rank):
        for j in range(n):
            result[i, j] = diag_vec[i] * matrix[i, j]
    return result
