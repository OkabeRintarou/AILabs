"""
Unit tests for Tensor class
"""

import pytest
import numpy as np
from tensor import Tensor


class TestTensorCreation:
    """Test Tensor creation methods"""

    def test_from_numpy(self):
        """Test creating tensor from numpy array"""
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        tensor = Tensor.from_numpy(arr, 'f32', name='weight')

        assert tensor.name == 'weight'
        assert tensor.shape == (2, 3)
        assert tensor.dtype == 'f32'
        assert tensor.size == 6
        assert tensor.ndim == 2
        assert np.array_equal(tensor.data, arr)

    def test_zeros(self):
        """Test creating tensor filled with zeros"""
        tensor = Tensor.zeros((3, 3), 'f32', name='bias')

        assert tensor.name == 'bias'
        assert tensor.shape == (3, 3)
        assert tensor.dtype == 'f32'
        assert tensor.size == 9
        assert np.all(tensor.data == 0)

    def test_zeros_different_dtypes(self):
        """Test zeros with different data types"""
        t_f64 = Tensor.zeros((2, 2), 'f64')
        assert t_f64.data.dtype == np.float64

        t_i32 = Tensor.zeros((2, 2), 'i32')
        assert t_i32.data.dtype == np.int32

        t_bool = Tensor.zeros((2, 2), 'bool')
        assert t_bool.data.dtype == np.bool_

    def test_ones(self):
        """Test creating tensor filled with ones"""
        tensor = Tensor.ones((2, 4), 'i32', name='mask')

        assert tensor.name == 'mask'
        assert tensor.shape == (2, 4)
        assert tensor.dtype == 'i32'
        assert tensor.size == 8
        assert np.all(tensor.data == 1)

    def test_random(self):
        """Test creating tensor with random values"""
        tensor = Tensor.random((2, 3), 'f32', name='input')

        assert tensor.name == 'input'
        assert tensor.shape == (2, 3)
        assert tensor.dtype == 'f32'
        assert tensor.size == 6
        assert tensor.data.dtype == np.float32

    def test_random_integer_dtype(self):
        """Test random with integer data type"""
        tensor = Tensor.random((3, 3), 'i32')

        assert tensor.dtype == 'i32'
        assert tensor.data.dtype == np.int32
        assert np.all((tensor.data >= 0) & (tensor.data < 100))

    def test_direct_creation(self):
        """Test creating tensor directly with constructor"""
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        tensor = Tensor(data=arr, shape=(3, ), dtype='f32', name='test')

        assert tensor.name == 'test'
        assert tensor.shape == (3, )
        assert tensor.dtype == 'f32'
        assert np.array_equal(tensor.data, arr)

    def test_shape_auto_update(self):
        """Test that shape is auto-updated from data"""
        arr = np.array([[1, 2], [3, 4]])
        tensor = Tensor(data=arr, shape=(1, 1), dtype='i32')  # Wrong shape

        # Should be updated to match data
        assert tensor.shape == (2, 2)

    def test_invalid_data_type(self):
        """Test that non-numpy array raises error"""
        with pytest.raises(TypeError, match="data must be a numpy array"):
            Tensor(data=[1, 2, 3], shape=(3, ), dtype='f32')


class TestTensorProperties:
    """Test Tensor properties"""

    def test_size_property(self):
        """Test size property"""
        tensor = Tensor.zeros((3, 4, 5), 'f32')
        assert tensor.size == 60

    def test_ndim_property(self):
        """Test ndim property"""
        t1 = Tensor.zeros((10, ), 'f32')
        assert t1.ndim == 1

        t2 = Tensor.zeros((3, 4), 'f32')
        assert t2.ndim == 2

        t3 = Tensor.zeros((2, 3, 4), 'f32')
        assert t3.ndim == 3

    def test_nbytes_property(self):
        """Test nbytes property"""
        tensor = Tensor.zeros((10, ), 'f32')
        assert tensor.nbytes == 40  # 10 * 4 bytes (float32)

        tensor_i64 = Tensor.zeros((10, ), 'i64')
        assert tensor_i64.nbytes == 80  # 10 * 8 bytes (int64)


class TestTensorRepresentation:
    """Test Tensor string representation"""

    def test_repr_with_name(self):
        """Test __repr__ with name"""
        tensor = Tensor.zeros((2, 3), 'f32', name='weight')
        repr_str = repr(tensor)

        assert "'weight'" in repr_str
        assert "(2, 3)" in repr_str
        assert "f32" in repr_str

    def test_repr_without_name(self):
        """Test __repr__ without name"""
        tensor = Tensor.zeros((2, 3), 'f32')
        repr_str = repr(tensor)

        assert "None" in repr_str
        assert "(2, 3)" in repr_str
        assert "f32" in repr_str

    def test_str(self):
        """Test __str__"""
        tensor = Tensor.ones((3, 3), 'i32', name='test')
        assert str(tensor) == repr(tensor)


class TestTensorOperations:
    """Test Tensor operations"""

    def test_copy(self):
        """Test tensor copy"""
        original = Tensor.random((2, 3), 'f32', name='original')
        copied = original.copy()

        assert copied.name == original.name
        assert copied.shape == original.shape
        assert copied.dtype == original.dtype
        assert np.array_equal(copied.data, original.data)

        # Verify it's a deep copy
        copied.data[0, 0] = 999
        assert original.data[0, 0] != 999

    def test_reshape(self):
        """Test tensor reshape"""
        tensor = Tensor.from_numpy(np.array([[1, 2, 3], [4, 5, 6]],
                                            dtype=np.float32),
                                   'f32',
                                   name='original')
        reshaped = tensor.reshape((3, 2))

        assert reshaped.shape == (3, 2)
        assert reshaped.dtype == tensor.dtype
        assert reshaped.name == tensor.name
        assert reshaped.size == tensor.size

    def test_reshape_to_1d(self):
        """Test reshaping to 1D"""
        tensor = Tensor.ones((2, 3, 4), 'f32')
        reshaped = tensor.reshape((24, ))

        assert reshaped.shape == (24, )
        assert reshaped.size == 24

    def test_transpose(self):
        """Test tensor transpose"""
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        tensor = Tensor.from_numpy(arr, 'f32', name='original')
        transposed = tensor.transpose()

        assert transposed.shape == (3, 2)
        assert transposed.dtype == tensor.dtype
        assert transposed.name == tensor.name
        assert transposed.data[0, 0] == tensor.data[0, 0]
        assert transposed.data[2, 1] == tensor.data[1, 2]

    def test_transpose_with_axes(self):
        """Test transpose with specified axes"""
        tensor = Tensor.zeros((2, 3, 4), 'f32')
        transposed = tensor.transpose(axes=(2, 0, 1))

        assert transposed.shape == (4, 2, 3)

    def test_flatten(self):
        """Test tensor flatten"""
        tensor = Tensor.from_numpy(np.array([[1, 2], [3, 4], [5, 6]],
                                            dtype=np.float32),
                                   'f32',
                                   name='matrix')
        flattened = tensor.flatten()

        assert flattened.shape == (6, )
        assert flattened.ndim == 1
        assert flattened.size == 6
        assert flattened.dtype == tensor.dtype
        assert flattened.name == tensor.name
        assert np.array_equal(flattened.data,
                              np.array([1, 2, 3, 4, 5, 6], dtype=np.float32))


class TestTensorEdgeCases:
    """Test edge cases and error handling"""

    def test_empty_tensor(self):
        """Test creating empty tensor"""
        tensor = Tensor.zeros((0, ), 'f32')
        assert tensor.size == 0
        assert tensor.shape == (0, )

    def test_1d_tensor(self):
        """Test 1D tensor"""
        tensor = Tensor.ones((10, ), 'f32')
        assert tensor.ndim == 1
        assert tensor.shape == (10, )

    def test_high_dimensional_tensor(self):
        """Test high dimensional tensor"""
        tensor = Tensor.zeros((2, 3, 4, 5, 6), 'f32')
        assert tensor.ndim == 5
        assert tensor.size == 2 * 3 * 4 * 5 * 6

    def test_single_element_tensor(self):
        """Test tensor with single element"""
        tensor = Tensor.ones((1, ), 'f32')
        assert tensor.size == 1
        assert tensor.data[0] == 1.0


class TestTensorIntegration:
    """Integration tests"""

    def test_create_and_manipulate(self):
        """Test creating tensor and performing multiple operations"""
        # Create
        tensor = Tensor.random((4, 6), 'f32', name='data')
        assert tensor.shape == (4, 6)

        # Reshape
        reshaped = tensor.reshape((2, 12))
        assert reshaped.shape == (2, 12)

        # Transpose
        transposed = reshaped.transpose()
        assert transposed.shape == (12, 2)

        # Flatten
        flattened = transposed.flatten()
        assert flattened.shape == (24, )
        assert flattened.size == 24

        # Copy
        copied = flattened.copy()
        assert copied.size == flattened.size

    def test_dtype_preservation(self):
        """Test that dtype is preserved through operations"""
        tensor = Tensor.ones((3, 4), 'i32', name='int_tensor')

        reshaped = tensor.reshape((2, 6))
        assert reshaped.dtype == 'i32'

        transposed = reshaped.transpose()
        assert transposed.dtype == 'i32'

        flattened = transposed.flatten()
        assert flattened.dtype == 'i32'

        copied = flattened.copy()
        assert copied.dtype == 'i32'


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
