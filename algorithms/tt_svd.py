# algorithms/tt_svd.py

"""
TT-SVD алгоритм: разложение плотного тензора в TT-формат.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from core.utils import compute_size
from processor_type.interface import BackendInterface


def tt_svd(
    tensor: DenseTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Возвращает TTTensor — тензор в TT-формате.

    Args:
        tensor:   DenseTensor с shape (n_0, n_1, ..., n_{d-1})
        backend:  интерфейс backend
        max_rank: максимальный TT-ранг (None = без ограничения)
        eps:      относительная точность усечения
    """
    tensor = _as_dense_tensor(tensor)
    if max_rank is not None and (type(max_rank) is not int or max_rank <= 0):
        raise ValueError("max_rank должен быть положительным целым числом или None")
    if eps < 0:
        raise ValueError("eps должен быть неотрицательным")
    d = tensor.ndim
    if d == 1:
        return TTTensor([tensor.reshape((1, tensor.shape[0], 1))])
    norm = tensor.norm()
    if norm > 1e-30:
        delta = eps * norm / math.sqrt(d - 1)
    else:
        delta = 0.0
    cores = []
    c = tensor.copy()
    r_prev = 1
    for k in range(d - 1):
        n_k = tensor.shape[k]
        rest_shape = tensor.shape[k + 1:]
        rows = r_prev * n_k
        cols = compute_size(rest_shape)
        matrix = c.reshape((rows, cols))
        u, s, vt = backend.svd(matrix, full_matrices=False)
        rank = _compute_truncated_rank(s, delta, max_rank)
        u = _truncate_columns(u, rank, backend)
        s = _truncate_vector(s, rank, backend)
        vt = _truncate_rows(vt, rank, backend)
        cores.append(u.reshape((r_prev, n_k, rank)))
        c = _multiply_diag_matrix(s, vt, rank, backend).reshape((rank,) + rest_shape)
        r_prev = rank
    cores.append(c.reshape((r_prev, tensor.shape[-1], 1)))
    return TTTensor(cores)


def _as_dense_tensor(tensor) -> DenseTensor:
    if isinstance(tensor, DenseTensor):
        return tensor
    if not hasattr(tensor, 'shape') or not hasattr(tensor, 'data'):
        raise TypeError("tensor должен быть DenseTensor")
    try:
        return DenseTensor(tuple(tensor.shape), data=list(tensor.data))
    except Exception as exc:
        raise TypeError("tensor должен быть DenseTensor") from exc


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _compute_truncated_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Возвращает ранг усечения по сингулярным значениям.

    Args:
        S:        DenseTensor (k,) — сингулярные значения по убыванию
        delta:    порог усечения
        max_rank: максимальный ранг (None = без ограничения)
    """
    if S.ndim != 1:
        raise ValueError("S должен быть одномерным тензором")
    if S.size == 0:
        raise ValueError("S не должен быть пустым")
    if max_rank is not None and (type(max_rank) is not int or max_rank <= 0):
        raise ValueError("max_rank должен быть положительным целым числом или None")
    values = [abs(value) for value in S.data]
    threshold = max(1e-12, 1e-8 * values[0]) if values else 1e-12
    rank = 0
    for value in values:
        if value > threshold:
            rank += 1
    rank = max(1, rank)
    rank = min(rank, S.size)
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

    Используется после SVD для усечения матрицы левых сингулярных векторов:
        U in R^{m x n} -> U_trunc in R^{m x rank}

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
    if diag_vec.shape[0] < rank or matrix.shape[0] < rank:
        raise ValueError("rank вне диапазона")
    n = matrix.shape[1]
    result = backend.zeros((rank, n))
    for i in range(rank):
        scale = diag_vec[i]
        for j in range(n):
            result[i, j] = scale * matrix[i, j]
    return result
