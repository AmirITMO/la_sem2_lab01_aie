# algorithms/canonical_form.py

"""
Приведение TT-тензора в канонические формы (полная правая и
левая ортогонализация ядер).
"""

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def left_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор в лево-канонической форме.

    Args:
        tt:      исходный тензор
        backend: интерфейс backend
    """
    cores = [core.copy() for core in tt.cores]
    for k in range(tt.order - 1):
        core = cores[k]
        r_left, n_k, r_right = core.shape
        matrix = core.reshape((r_left * n_k, r_right))

        if matrix.shape[0] >= matrix.shape[1]:
            q, transfer = backend.qr(matrix)
            rank = r_right
            cores[k] = q.reshape((r_left, n_k, rank))
        else:
            u, s, vt = backend.svd(matrix, full_matrices=False)
            rank = _numerical_rank(s)
            u = _truncate_columns(u, rank, backend)
            s = _truncate_vector(s, rank, backend)
            vt = _truncate_rows(vt, rank, backend)
            transfer = _multiply_diag_matrix(s, vt, rank, backend)
            cores[k] = u.reshape((r_left, n_k, rank))

        cores[k + 1] = _apply_left_transfer(
            transfer,
            cores[k + 1],
            rank,
            r_right,
            backend,
        )
    return TTTensor(cores)


def right_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор в право-канонической форме.

    Args:
        tt:      исходный тензор
        backend: интерфейс backend
    """
    cores = [core.copy() for core in tt.cores]
    for k in range(tt.order - 1, 0, -1):
        core = cores[k]
        r_left, n_k, r_right = core.shape
        matrix = core.reshape((r_left, n_k * r_right))

        if matrix.shape[1] >= matrix.shape[0]:
            q, r = backend.qr(_transpose_matrix(matrix, backend))
            rank = r_left
            transfer = _transpose_matrix(r, backend)
            cores[k] = _transpose_matrix(q, backend).reshape((rank, n_k, r_right))
        else:
            u, s, vt = backend.svd(matrix, full_matrices=False)
            rank = _numerical_rank(s)
            u = _truncate_columns(u, rank, backend)
            s = _truncate_vector(s, rank, backend)
            vt = _truncate_rows(vt, rank, backend)
            transfer = _multiply_columns_by_diag(u, s, backend)
            cores[k] = vt.reshape((rank, n_k, r_right))

        cores[k - 1] = _apply_right_transfer(
            cores[k - 1],
            transfer,
            rank,
            r_left,
            backend,
        )
    return TTTensor(cores)


def _apply_left_transfer(
    transfer: DenseTensor,
    next_core: DenseTensor,
    rank: int,
    old_rank: int,
    backend: BackendInterface,
) -> DenseTensor:
    _, n_next, r_next = next_core.shape
    result = backend.zeros((rank, n_next, r_next))
    for beta in range(rank):
        for i_next in range(n_next):
            for gamma in range(r_next):
                value = 0.0
                for alpha in range(old_rank):
                    value += transfer[beta, alpha] * next_core[alpha, i_next, gamma]
                result[beta, i_next, gamma] = value
    return result


def _apply_right_transfer(
    prev_core: DenseTensor,
    transfer: DenseTensor,
    rank: int,
    old_rank: int,
    backend: BackendInterface,
) -> DenseTensor:
    r_prev, n_prev, _ = prev_core.shape
    result = backend.zeros((r_prev, n_prev, rank))
    for alpha in range(r_prev):
        for i_prev in range(n_prev):
            for beta in range(rank):
                value = 0.0
                for gamma in range(old_rank):
                    value += prev_core[alpha, i_prev, gamma] * transfer[gamma, beta]
                result[alpha, i_prev, beta] = value
    return result


def _transpose_matrix(matrix: DenseTensor, backend: BackendInterface) -> DenseTensor:
    if matrix.ndim != 2:
        raise ValueError("matrix должен быть двумерным")
    m, n = matrix.shape
    result = backend.zeros((n, m))
    for i in range(m):
        for j in range(n):
            result[j, i] = matrix[i, j]
    return result


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _numerical_rank(
    S: DenseTensor,
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-12
) -> int:
    """
    Возвращает числовой ранг матрицы по вектору сингулярных значений.

    Сингулярное число \sigma_i считаем ненулевым, если:
        |\sigma_i| > max(abs_tol, rel_tol * max(\sigma_1, ..., \sigma_n))

    Args:
        S:       одномерный тензор формы (k,) — сингулярные значения
                 в порядке убывания
        rel_tol: относительный допуск (по умолчанию 1e-8)
        abs_tol: абсолютный допуск (по умолчанию 1e-12)
    """
    if S.ndim != 1:
        raise ValueError("S должен быть одномерным")
    if S.size == 0:
        raise ValueError("S не должен быть пустым")
    max_s = max(abs(value) for value in S.data)
    threshold = max(abs_tol, rel_tol * max_s)
    rank = sum(1 for value in S.data if abs(value) > threshold)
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
        rank:     длина диагонального вектора
        backend:  интерфейс backend
    """
    if diag_vec.ndim != 1 or matrix.ndim != 2:
        raise ValueError("некорректные размерности")
    if rank < 1 or diag_vec.shape[0] < rank or matrix.shape[0] < rank:
        raise ValueError("rank вне диапазона")
    n = matrix.shape[1]
    result = backend.zeros((rank, n))
    for i in range(rank):
        scale = diag_vec[i]
        for j in range(n):
            result[i, j] = scale * matrix[i, j]
    return result


def _multiply_columns_by_diag(
    matrix: DenseTensor,
    diag_vec: DenseTensor,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает результат произведения обычной матрицы на диагональную:
        matrix @ diag(diag_vec)

    Args:
        matrix:   двумерный тензор формы (m, n)
        diag_vec: одномерный тензор формы (rank,), содержащий диагональные элементы
        backend:  интерфейс backend
    """
    if matrix.ndim != 2 or diag_vec.ndim != 1:
        raise ValueError("некорректные размерности")
    m, n = matrix.shape
    if diag_vec.shape[0] != n:
        raise ValueError("длина diag_vec должна совпадать с числом столбцов matrix")
    result = backend.zeros((m, n))
    for i in range(m):
        for j in range(n):
            result[i, j] = matrix[i, j] * diag_vec[j]
    return result
