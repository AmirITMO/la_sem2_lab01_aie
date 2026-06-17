# core/dense_tensor.py

"""Функции для работы с тензорами в стандартной плотной форме."""


from __future__ import annotations

import random
import math

from core.utils import (
    validate_shape,
    compute_size,
    compute_strides,
    multi_index_to_flat,
    flat_to_multi_index,
    check_shapes_match,
)


class DenseTensor:
    """
    Плотный тензор произвольного порядка.

    Атрибуты:
        shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        ndim:    порядок тензора (число мод)
        size:    общее число элементов
        data:    плоский список значений (row-major / C-order)
        strides: шаги для перевода мультииндекса в плоский индекс
    """

    __slots__ = ('shape', 'ndim', 'size', 'data', 'strides')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(
        self,
        shape: tuple[int, ...] | list[int],
        data: list[float] | None = None,
        fill: float = 0.0
    ) -> None:
        """
        Создаёт тензор заданной формы.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            data:  плоский список значений (если None — заполняется fill)
            fill:  значение для заполнения (по умолчанию 0.0)
        """
        self.shape = validate_shape(shape)
        self.ndim = len(self.shape)
        self.size = compute_size(self.shape)
        self.strides = compute_strides(self.shape)
        if data is None:
            self.data = [fill] * self.size
        else:
            if len(data) != self.size:
                raise ValueError(
                    f"Длина data={len(data)} не совпадает с size={self.size}"
                )
            self.data = list(data)

    @staticmethod
    def zeros(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный нулями.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=0.0)

    @staticmethod
    def ones(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный единицами.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=1.0)

    @staticmethod
    def random(
        shape: tuple[int, ...] | list[int],
        low: int = -5,
        high: int = 5,
        integer: bool = True,
        seed: int | None = None
    ) -> DenseTensor:
        """
        Возвращает тензор со случайными значениями.

        Args:
            shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            low:     нижняя граница значений тензора
            high:    верхняя граница значений тензора
            integer: True — целые числа, False — вещественные
            seed:    seed для воспроизводимости (None — без фиксации)

        NB: эта функция не тестируется, ее можно использовать для отладки
        """
        shape_tuple = validate_shape(shape)
        rng = random.Random(seed)
        size = compute_size(shape_tuple)
        if integer:
            data = [rng.randint(low, high) for _ in range(size)]
        else:
            data = [rng.uniform(low, high) for _ in range(size)]
        return DenseTensor(shape_tuple, data=data)

    @staticmethod
    def from_nested_list(nested: list) -> DenseTensor:
        """
        Создаёт тензор из вложенного списка Python.
        Автоматически определяет shape.

        Args:
            nested: список
        """
        sequence_types = (list, tuple)

        def get_shape(value):
            if not isinstance(value, sequence_types):
                return ()
            if len(value) == 0:
                raise ValueError("вложенные списки не должны быть пустыми")
            first_shape = get_shape(value[0])
            for item in value[1:]:
                if get_shape(item) != first_shape:
                    raise ValueError("вложенный список должен быть прямоугольным")
            return (len(value),) + first_shape

        def flatten(value, result):
            if isinstance(value, sequence_types):
                for item in value:
                    flatten(item, result)
            else:
                result.append(value)

        if not isinstance(nested, sequence_types):
            raise TypeError("nested должен быть list")
        shape = get_shape(nested)
        if len(shape) == 0:
            raise ValueError("nested должен задавать тензор положительного порядка")
        data = []
        flatten(nested, data)
        return DenseTensor(shape, data=data)

    # ────────────────────────────────────────────
    # Индексация
    # ────────────────────────────────────────────

    def _validate_index(
        self,
        multi_index: tuple[int, ...] | int
    ) -> tuple[int, ...]:
        """
        Возвращает нормализованный мультииндекс в виде кортежа.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
        """
        if type(multi_index) is int:
            if self.ndim != 1:
                raise IndexError("целочисленный индекс допустим только для 1D тензора")
            multi_index = (multi_index,)
        elif isinstance(multi_index, list):
            multi_index = tuple(multi_index)
        elif not isinstance(multi_index, tuple):
            raise TypeError("индекс должен быть int, tuple или list")
        if len(multi_index) != self.ndim:
            raise IndexError(
                f"Ожидалось {self.ndim} индексов, получено {len(multi_index)}"
            )
        checked = []
        for index, dim in zip(multi_index, self.shape):
            if type(index) is not int:
                raise TypeError("индексы должны быть целыми числами")
            if index < 0 or index >= dim:
                raise IndexError("индекс вне диапазона")
            checked.append(index)
        return tuple(checked)

    def __getitem__(self, multi_index: tuple[int, ...] | int) -> float:
        """
        Возвращает значение элемента по заданному мультииндексу.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
        """
        index = self._validate_index(multi_index)
        return self.data[multi_index_to_flat(index, self.strides)]

    def __setitem__(
        self,
        multi_index: tuple[int, ...] | int,
        value: float
    ) -> None:
        """
        Устанавливает новое значение элемента по заданному мультииндексу.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
            value:       новое значение (число)
        """
        index = self._validate_index(multi_index)
        self.data[multi_index_to_flat(index, self.strides)] = value

    # ────────────────────────────────────────────
    # Преобразования формы
    # ────────────────────────────────────────────

    def reshape(self, new_shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает новый объект тензора с новой формой и скопированными данными.

        Args:
            new_shape: кортеж новых размеров (n'_0, n'_1, ..., n'_{k-1})
        """
        new_shape = validate_shape(new_shape)
        if compute_size(new_shape) != self.size:
            raise ValueError("reshape должен сохранять общее число элементов")
        return DenseTensor(new_shape, data=self.data[:])

    def unfolding(self, mode: int) -> DenseTensor:
        """
        Возвращает матрицу — развертку тензора по моде n.

        Args:
            mode: номер моды (0 ≤ mode < ndim), которая становится индексом строк
        """
        if type(mode) is not int:
            raise TypeError("mode должен быть целым числом")
        if mode < 0 or mode >= self.ndim:
            raise ValueError("mode вне диапазона")
        row_count = self.shape[mode]
        col_shape = self.shape[:mode] + self.shape[mode + 1:]
        col_count = compute_size(col_shape) if col_shape else 1
        col_strides = compute_strides(col_shape) if col_shape else ()
        result = DenseTensor.zeros((row_count, col_count))
        for flat, value in enumerate(self.data):
            index = flat_to_multi_index(flat, self.shape)
            row = index[mode]
            col_index = index[:mode] + index[mode + 1:]
            col = multi_index_to_flat(col_index, col_strides) if col_index else 0
            result[row, col] = value
        return result

    def left_unfolding(self, k: int) -> DenseTensor:
        """
        Возвращает матрицу — "левую развертку" тензора для TT-SVD.

        Args:
            k: номер границы разбиения (0 ≤ k < ndim - 1)
        """
        if type(k) is not int:
            raise TypeError("k должен быть целым числом")
        if k < 0 or k >= self.ndim - 1:
            raise ValueError("k должен удовлетворять 0 ≤ k < ndim - 1")
        left_size = compute_size(self.shape[:k + 1])
        right_size = compute_size(self.shape[k + 1:])
        return DenseTensor((left_size, right_size), data=self.data[:])

    # ────────────────────────────────────────────
    # Копирование
    # ────────────────────────────────────────────

    def copy(self) -> DenseTensor:
        """Возвращает глубокую копию тензора."""
        return DenseTensor(self.shape, data=self.data[:])

    # ────────────────────────────────────────────
    # Арифметика
    # ────────────────────────────────────────────

    def norm(self) -> float:
        """Возвращает Фробениусову норму тензора."""
        return math.sqrt(sum(value * value for value in self.data))

    def __add__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает тензор — результат поэлементного сложения: t1 + t2.

        Args:
            other: t2
        """
        if not _is_dense_tensor_like(other):
            return NotImplemented
        other_shape = tuple(other.shape)
        check_shapes_match(self.shape, other_shape)
        data = [a + b for a, b in zip(self.data, other.data)]
        return DenseTensor(self.shape, data=data)

    def __radd__(self, other: DenseTensor) -> DenseTensor:
        if not _is_dense_tensor_like(other):
            return NotImplemented
        other_shape = tuple(other.shape)
        check_shapes_match(self.shape, other_shape)
        data = [a + b for a, b in zip(other.data, self.data)]
        return DenseTensor(self.shape, data=data)

    def __sub__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает тензор — результат поэлементного вычитания: t1 - t2.

        Args:
            other: t2
        """
        if not _is_dense_tensor_like(other):
            return NotImplemented
        other_shape = tuple(other.shape)
        check_shapes_match(self.shape, other_shape)
        data = [a - b for a, b in zip(self.data, other.data)]
        return DenseTensor(self.shape, data=data)

    def __rsub__(self, other: DenseTensor) -> DenseTensor:
        if not _is_dense_tensor_like(other):
            return NotImplemented
        other_shape = tuple(other.shape)
        check_shapes_match(self.shape, other_shape)
        data = [a - b for a, b in zip(other.data, self.data)]
        return DenseTensor(self.shape, data=data)

    def __mul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает тензор — результат умножения тензора на скаляр: t1 * scalar.

        Args:
            scalar: число
        """
        if not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
            return NotImplemented
        return DenseTensor(self.shape, data=[scalar * value for value in self.data])

    def __rmul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает тензор — результат умножения тензора на скаляр: scalar * t1.

        Args:
            scalar: число, на которое умножаем
        """
        return self.__mul__(scalar)

    def __neg__(self) -> DenseTensor:
        """Возвращает тензор — результат умножения тензора на -1."""
        return self * -1

    # ────────────────────────────────────────────
    # Сравнение и отладка
    # ────────────────────────────────────────────

    def allclose(
        self,
        other: DenseTensor,
        atol: float = 1e-8,
        rtol: float = 1e-5
    ) -> bool:
        """
        Возвращает True, если тензоры равны с заданной точностью.

        Условие равенства: shape равны и для каждой пары элементов
        тензоров с равными индексами выполняется:
            |a - b| <= atol + rtol * max(|a|, |b|)


        Args:
            other: DenseTensor для сравнения
            atol:  абсолютная погрешность (по умолчанию 1e-8)
            rtol:  относительная погрешность (по умолчанию 1e-5)
        """
        if not _is_dense_tensor_like(other):
            return False
        if self.shape != tuple(other.shape):
            return False
        for a, b in zip(self.data, other.data):
            if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
                return False
        return True

    def to_nested_list(self) -> list:
        """Возвращает тензор в формате вложенного списка."""
        def build(offset, shape):
            if len(shape) == 1:
                return self.data[offset:offset + shape[0]]
            step = compute_size(shape[1:])
            return [build(offset + i * step, shape[1:]) for i in range(shape[0])]

        return build(0, self.shape)

    def __repr__(self) -> str:
        """
        Возвращает строковое представление тензора для отладки.

        NB: эта функция не проверяется тестами, ее реализация может быть произвольной
        """
        return f"DenseTensor(shape={self.shape}, data={self.data})"

    def __str__(self) -> str:
        """Возвращает строковое представление тензора для отладки."""
        return self.__repr__()


def _is_dense_tensor_like(value) -> bool:
    if not hasattr(value, 'shape') or not hasattr(value, 'data'):
        return False
    shape = value.shape
    data = value.data
    if not isinstance(shape, (tuple, list)):
        return False
    if not isinstance(data, list):
        return False
    try:
        return compute_size(validate_shape(shape)) == len(data)
    except (TypeError, ValueError):
        return False
