# NumPy — Fundamentals and Machine Learning Examples

NumPy is Python's core library for fast numerical computing with multidimensional arrays.

## Install

```bash
python -m pip install numpy
```

```python
import numpy as np
```

## 1. Array creation and attributes

```python
vector = np.array([10, 20, 30])
matrix = np.array([[1, 2, 3], [4, 5, 6]])

print(np.zeros((2, 3)))
print(np.ones((2, 2)))
print(np.arange(0, 10, 2))
print(np.linspace(0, 1, 5))
print(np.eye(3))

print(matrix.ndim)    # 2
print(matrix.shape)   # (2, 3)
print(matrix.size)    # 6
print(matrix.dtype)   # dtype depends on the platform and inputs
```

## 2. Indexing and slicing

```python
print(vector[0])      # 10
print(vector[-1])     # 30
print(vector[1:])     # [20 30]
print(matrix[0, 1])   # 2
print(matrix[:, 1])   # [2 5] (second column)
print(matrix[1, :])   # [4 5 6] (second row)
```

Basic NumPy slicing usually produces a **view** of the original array. Use `copy()` when you need independent data.

## 3. Vectorized mathematical operations

```python
print(vector + 5)
print(vector * 2)
print(vector ** 2)
print(vector > 15)
print(matrix + np.array([10, 20, 30]))  # broadcasting
```

## 4. Statistical functions and axes

```python
print(np.mean(matrix))
print(np.median(matrix))
print(np.std(matrix))
print(np.min(matrix))
print(np.max(matrix))
print(np.sum(matrix, axis=0))  # [5 7 9], one sum per column
print(np.sum(matrix, axis=1))  # [6 15], one sum per row
```

- `axis=0`: reduce along rows, returning one result per column.
- `axis=1`: reduce along columns, returning one result per row.

## 5. Reshaping and flattening

```python
numbers = np.arange(12)
grid = numbers.reshape(3, 4)
print(grid)
print(grid.flatten())  # always returns a copy
print(grid.ravel())    # returns a view when possible
```

## 6. Practical ML example: standardizing features

```python
features = np.array([
    [20.0, 50000.0],
    [30.0, 70000.0],
    [40.0, 90000.0]
])

means = features.mean(axis=0)
stds = features.std(axis=0)
standardized = (features - means) / stds
print(standardized)
```

In real ML pipelines, calculate mean and standard deviation **only from training data**, then apply those values to validation and test sets to prevent data leakage.

## NumPy versus Pandas

NumPy is best for numerical array operations, broadcasting, and linear algebra. Pandas provides labeled rows and columns, heterogeneous tabular data, convenient filtering, joins, missing-value handling, and file I/O.
