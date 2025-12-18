"""
Tensor class for storing weight, input, and intermediate data
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class Tensor:
    """
    Represents a tensor for storing weight, input, or intermediate data
    
    Attributes:
        data: The actual tensor data as numpy array
        shape: Shape of the tensor
        dtype: Data type (f32, f64, i32, etc.)
        name: Optional name identifier for the tensor
    """
    data: np.ndarray
    shape: Tuple[int, ...]
    dtype: str
    name: Optional[str] = None

    def __post_init__(self):
        """Validate tensor after initialization"""
        if not isinstance(self.data, np.ndarray):
            raise TypeError("data must be a numpy array")

        # Update shape from data if not explicitly provided or inconsistent
        if self.shape != self.data.shape:
            self.shape = self.data.shape

    @property
    def size(self) -> int:
        """Return total number of elements in the tensor"""
        return self.data.size

    @property
    def ndim(self) -> int:
        """Return number of dimensions"""
        return self.data.ndim

    @property
    def nbytes(self) -> int:
        """Return total bytes consumed by the tensor data"""
        return self.data.nbytes

    def __repr__(self) -> str:
        name_str = f"'{self.name}'" if self.name else "None"
        return f"Tensor(name={name_str}, shape={self.shape}, dtype={self.dtype})"

    def __str__(self) -> str:
        return self.__repr__()

    @classmethod
    def from_numpy(cls,
                   array: np.ndarray,
                   dtype_str: str,
                   name: Optional[str] = None) -> 'Tensor':
        """
        Create a Tensor from a numpy array
        
        Args:
            array: Numpy array containing the data
            dtype_str: PNNX dtype string (f32, i32, etc.)
            name: Optional name for the tensor
            
        Returns:
            Tensor instance
        """
        return cls(data=array, shape=array.shape, dtype=dtype_str, name=name)

    @classmethod
    def zeros(cls,
              shape: Tuple[int, ...],
              dtype_str: str = 'f32',
              name: Optional[str] = None) -> 'Tensor':
        """
        Create a tensor filled with zeros
        
        Args:
            shape: Shape of the tensor
            dtype_str: PNNX dtype string (f32, i32, etc.)
            name: Optional name for the tensor
            
        Returns:
            Tensor instance filled with zeros
        """
        dtype_map = {
            'f32': np.float32,
            'f64': np.float64,
            'f16': np.float16,
            'i32': np.int32,
            'i64': np.int64,
            'i16': np.int16,
            'i8': np.int8,
            'u8': np.uint8,
            'bool': np.bool_
        }
        np_dtype = dtype_map.get(dtype_str, np.float32)
        data = np.zeros(shape, dtype=np_dtype)
        return cls(data=data, shape=shape, dtype=dtype_str, name=name)

    @classmethod
    def ones(cls,
             shape: Tuple[int, ...],
             dtype_str: str = 'f32',
             name: Optional[str] = None) -> 'Tensor':
        """
        Create a tensor filled with ones
        
        Args:
            shape: Shape of the tensor
            dtype_str: PNNX dtype string (f32, i32, etc.)
            name: Optional name for the tensor
            
        Returns:
            Tensor instance filled with ones
        """
        dtype_map = {
            'f32': np.float32,
            'f64': np.float64,
            'f16': np.float16,
            'i32': np.int32,
            'i64': np.int64,
            'i16': np.int16,
            'i8': np.int8,
            'u8': np.uint8,
            'bool': np.bool_
        }
        np_dtype = dtype_map.get(dtype_str, np.float32)
        data = np.ones(shape, dtype=np_dtype)
        return cls(data=data, shape=shape, dtype=dtype_str, name=name)

    @classmethod
    def random(cls,
               shape: Tuple[int, ...],
               dtype_str: str = 'f32',
               name: Optional[str] = None) -> 'Tensor':
        """
        Create a tensor filled with random values
        
        Args:
            shape: Shape of the tensor
            dtype_str: PNNX dtype string (f32, i32, etc.)
            name: Optional name for the tensor
            
        Returns:
            Tensor instance filled with random values
        """
        dtype_map = {
            'f32': np.float32,
            'f64': np.float64,
            'f16': np.float16,
            'i32': np.int32,
            'i64': np.int64,
            'i16': np.int16,
            'i8': np.int8,
            'u8': np.uint8
        }
        np_dtype = dtype_map.get(dtype_str, np.float32)

        if dtype_str in ('f32', 'f64', 'f16'):
            data = np.random.randn(*shape).astype(np_dtype)
        else:
            data = np.random.randint(0, 100, size=shape, dtype=np_dtype)

        return cls(data=data, shape=shape, dtype=dtype_str, name=name)

    def copy(self) -> 'Tensor':
        """Create a deep copy of this tensor"""
        return Tensor(data=self.data.copy(),
                      shape=self.shape,
                      dtype=self.dtype,
                      name=self.name)

    def reshape(self, new_shape: Tuple[int, ...]) -> 'Tensor':
        """
        Reshape the tensor to a new shape
        
        Args:
            new_shape: New shape for the tensor
            
        Returns:
            New Tensor with reshaped data
        """
        reshaped_data = self.data.reshape(new_shape)
        return Tensor(data=reshaped_data,
                      shape=new_shape,
                      dtype=self.dtype,
                      name=self.name)

    def transpose(self, axes: Optional[Tuple[int, ...]] = None) -> 'Tensor':
        """
        Transpose the tensor
        
        Args:
            axes: Permutation of axes. If None, reverse the dimensions
            
        Returns:
            New Tensor with transposed data
        """
        transposed_data = np.transpose(self.data, axes=axes)
        return Tensor(data=transposed_data,
                      shape=transposed_data.shape,
                      dtype=self.dtype,
                      name=self.name)

    def flatten(self) -> 'Tensor':
        """
        Flatten the tensor to 1D
        
        Returns:
            New flattened Tensor
        """
        flattened_data = self.data.flatten()
        return Tensor(data=flattened_data,
                      shape=flattened_data.shape,
                      dtype=self.dtype,
                      name=self.name)
