# core/tt_tensor.py

"""
Тензор в TT-формате (Tensor Train).

TT-тензор порядка d с shape (n_0, n_1, ..., n_{d-1}) хранится как
список d ядер (cores), где k-е ядро — это 3D DenseTensor с shape:
    (r_k, n_k, r_{k+1})

Граничные условия: r_0 = r_d = 1.

TT-ранги: (r_0, r_1, ..., r_d) = (1, r_1, ..., r_{d-1}, 1).
"""

from __future__ import annotations

import random

from core.dense_tensor import DenseTensor
from core.utils import validate_shape, compute_size, flat_to_multi_index


class TTTensor:
    """
    Тензор в TT-формате.

    Атрибуты:
        cores:  список DenseTensor, каждый с shape (r_k, n_k, r_{k+1})
        order:  порядок тензора d (число мод)
        shape:  кортеж (n_0, n_1, ..., n_{d-1})
        ranks:  кортеж TT-рангов (r_0, r_1, ..., r_d), r_0 = r_d = 1
    """

    __slots__ = ('cores', 'order', 'shape', 'ranks')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(self, cores: list[DenseTensor]) -> None:
        """
        Создаёт TT-тензор из списка ядер.

        Args:
            cores: список DenseTensor, каждый с shape (r_k, n_k, r_{k+1})
        """
        if not isinstance(cores, list):
            raise TypeError("cores должен быть списком")
        if len(cores) == 0:
            raise ValueError("список cores не может быть пустым")
        normalized_cores = []
        for core in cores:
            if not isinstance(core, DenseTensor):
                if not hasattr(core, 'shape') or not hasattr(core, 'data'):
                    raise TypeError("каждое ядро должно быть DenseTensor")
                core = DenseTensor(tuple(core.shape), data=list(core.data))
            if core.ndim != 3:
                raise ValueError("каждое TT-ядро должно иметь порядок 3")
            normalized_cores.append(core)
        cores = normalized_cores
        if cores[0].shape[0] != 1:
            raise ValueError("первый TT-ранг должен быть равен 1")
        if cores[-1].shape[2] != 1:
            raise ValueError("последний TT-ранг должен быть равен 1")
        for i in range(len(cores) - 1):
            if cores[i].shape[2] != cores[i + 1].shape[0]:
                raise ValueError("соседние TT-ранги должны совпадать")
        self.cores = list(cores)
        self.order = len(cores)
        self.shape = tuple(core.shape[1] for core in cores)
        self.ranks = (cores[0].shape[0],) + tuple(core.shape[2] for core in cores)
        validate_shape(self.shape)


    @staticmethod
    def random(shape, ranks, seed=None):
        """
        Создаёт случайный TT-тензор с заданными рангами.

        Args:
            shape:  кортеж размеров мод (n_0, ..., n_{d-1})
            ranks:  кортеж TT-рангов (r_0, r_1, ..., r_d)
                    или список внутренних рангов (r_1, ..., r_{d-1})
            seed:   seed для воспроизводимости

        NB: это отладочная функция, она не проверяется тестами
        """
        shape = validate_shape(shape)
        if not isinstance(ranks, (tuple, list)):
            raise TypeError("ranks должен быть tuple или list")
        if len(ranks) == len(shape) - 1:
            ranks = (1,) + tuple(ranks) + (1,)
        elif len(ranks) == len(shape) + 1:
            ranks = tuple(ranks)
        else:
            raise ValueError("некорректная длина ranks")
        ranks = validate_shape(list(ranks))
        if ranks[0] != 1 or ranks[-1] != 1:
            raise ValueError("граничные TT-ранги должны быть равны 1")
        rng = random.Random(seed)
        cores = []
        for k, n in enumerate(shape):
            core_shape = (ranks[k], n, ranks[k + 1])
            data = [rng.uniform(-1.0, 1.0) for _ in range(compute_size(core_shape))]
            cores.append(DenseTensor(core_shape, data=data))
        return TTTensor(cores)

    # ────────────────────────────────────────────
    # Доступ к элементам
    # ────────────────────────────────────────────

    def get_element(
        self,
        indices: tuple[int, ...] | list[int]
    ) -> float:
        """
        Возвращает элемент TT-тензора по его мультииндексу.

        Args:
            indices: кортеж/список длины d
        """
        if isinstance(indices, list):
            indices = tuple(indices)
        if not isinstance(indices, tuple):
            raise TypeError("indices должен быть tuple или list")
        if len(indices) != self.order:
            raise ValueError("длина indices должна равняться порядку TT-тензора")
        for index, dim in zip(indices, self.shape):
            if type(index) is not int:
                raise TypeError("индексы должны быть целыми числами")
            if index < 0 or index >= dim:
                raise IndexError("индекс вне диапазона")
        current = [1.0]
        for mode, index in enumerate(indices):
            core = self.cores[mode]
            r_left, _, r_right = core.shape
            next_values = [0.0] * r_right
            for alpha in range(r_left):
                for beta in range(r_right):
                    next_values[beta] += current[alpha] * core[alpha, index, beta]
            current = next_values
        return current[0]

    # ────────────────────────────────────────────
    # Восстановление полного тензора
    # ────────────────────────────────────────────

    def full(self) -> DenseTensor:
        """Возвращает полный DenseTensor из его TT-формата."""
        result = DenseTensor.zeros(self.shape)
        for flat in range(result.size):
            index = flat_to_multi_index(flat, self.shape)
            result.data[flat] = self.get_element(index)
        return result

    # ────────────────────────────────────────────
    # Информация и отладка
    # ────────────────────────────────────────────

    def core_sizes(self) -> list[tuple[int, ...]]:
        """Возвращает размеры всех ядер."""
        return [core.shape for core in self.cores]

    def total_storage(self) -> int:
        """
        Возвращает общее число элементов во всех ядрах.
        Это то, сколько памяти реально занимает TT-тензор.
        """
        return sum(core.size for core in self.cores)

    def compression_ratio(self) -> float:
        """
        Возвращает отношение числа элементов полного тензора к числу
        элементов TT-тензора. Показывает, насколько TT-формат компактнее.
        """
        return compute_size(self.shape) / self.total_storage()

    def copy(self) -> TTTensor:
        """Возвращает глубокую копию TT-тензора."""
        return TTTensor([core.copy() for core in self.cores])

    def __repr__(self) -> str:
        """
        Возвращает строковое представление TT-тензора для отладки.

        Формирует многострочную строку с основной служебной информацией
        об объекте:
            - порядок тензора (order),
            - исходная форма (shape),
            - TT-ранги (ranks),
            - размеры TT-ядер (cores),
            - суммарный объём хранения в элементах.

        NB: это отладочная функция, которая не покрывается тестами
        """
        return (
            f"TTTensor(order={self.order}, shape={self.shape}, "
            f"ranks={self.ranks}, cores={self.core_sizes()}, "
            f"storage={self.total_storage()})"
        )

    def __str__(self) -> str:
        """
        Возвращает строковое представление TT-тензора.

        Делегирует работу методу __repr__, обеспечивая единый формат
        отображения при вызове.
        """
        return self.__repr__()
