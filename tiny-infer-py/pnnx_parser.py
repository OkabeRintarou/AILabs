"""
PNNX Parser - Python implementation for parsing PNNX param and bin files

Based on the PNNX format specification from:
https://github.com/Tencent/ncnn/tree/master/tools/pnnx
"""

import os
import re
import zipfile
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field


@dataclass
class Operand:
    """Represents a tensor operand in the graph"""
    name: str
    shape: Optional[List[int]] = None
    dtype: Optional[str] = None
    producer: Optional[str] = None  # operator name that produces this operand
    consumers: List[str] = field(
        default_factory=list)  # operator names that consume this operand


@dataclass
class Operator:
    """Represents an operator/layer in the graph"""
    type: str
    name: str
    input_count: int
    output_count: int
    inputs: List[str]
    outputs: List[str]
    params: Dict[str, Any] = field(default_factory=dict)
    weights: Dict[str, Tuple[List[int], str]] = field(
        default_factory=dict)  # name -> (shape, dtype)
    input_params: Dict[str, str] = field(
        default_factory=dict)  # params that reference inputs
    shape_params: Dict[str, List[int]] = field(
        default_factory=dict)  # tensor shape params

    def __repr__(self):
        return f"Operator(type={self.type}, name={self.name}, inputs={self.inputs}, outputs={self.outputs})"


class PNNXParser:
    """Parser for PNNX model files (.param and .bin)"""

    MAGIC_NUMBER = 7767517

    def __init__(self):
        self.operators: List[Operator] = []
        self.operands: Dict[str, Operand] = {}
        self.operator_count: int = 0
        self.operand_count: int = 0
        self.weights_data: Dict[str, np.ndarray] = {}

    def parse_param(self, param_path: str) -> None:
        """
        Parse PNNX param file
        
        Args:
            param_path: Path to .pnnx.param file
        """
        with open(param_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        if not lines:
            raise ValueError("Empty param file")

        # Parse magic number
        magic = int(lines[0])
        if magic != self.MAGIC_NUMBER:
            raise ValueError(
                f"Invalid magic number: {magic}, expected {self.MAGIC_NUMBER}")

        # Parse operator count and operand count
        counts = lines[1].split()
        self.operator_count = int(counts[0])
        self.operand_count = int(counts[1])

        # Parse operators
        for i in range(2, 2 + self.operator_count):
            op = self._parse_operator_line(lines[i])
            self.operators.append(op)

            # Build operand graph
            for input_name in op.inputs:
                if input_name not in self.operands:
                    self.operands[input_name] = Operand(name=input_name)
                self.operands[input_name].consumers.append(op.name)

            for output_name in op.outputs:
                if output_name not in self.operands:
                    self.operands[output_name] = Operand(name=output_name)
                self.operands[output_name].producer = op.name

    def _parse_operator_line(self, line: str) -> Operator:
        """
        Parse a single operator line from param file
        
        Format: [type] [name] [input_count] [output_count] [input_operands] [output_operands] [params]
        """
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid operator line: {line}")

        op_type = parts[0]
        op_name = parts[1]
        input_count = int(parts[2])
        output_count = int(parts[3])

        # Parse input and output operands
        idx = 4
        inputs = []
        for _ in range(input_count):
            if idx >= len(parts):
                raise ValueError(f"Not enough input operands in line: {line}")
            inputs.append(parts[idx])
            idx += 1

        outputs = []
        for _ in range(output_count):
            if idx >= len(parts):
                raise ValueError(f"Not enough output operands in line: {line}")
            outputs.append(parts[idx])
            idx += 1

        # Parse parameters
        params = {}
        weights = {}
        input_params = {}
        shape_params = {}

        for i in range(idx, len(parts)):
            param_str = parts[i]
            if '=' not in param_str:
                continue

            key, value = param_str.split('=', 1)

            # Weight parameter (prefixed with @)
            if key.startswith('@'):
                key = key[1:]
                shape, dtype = self._parse_weight_spec(value)
                weights[key] = (shape, dtype)
            # Shape parameter (prefixed with #)
            elif key.startswith('#'):
                key = key[1:]
                shape, dtype = self._parse_shape(value)
                shape_params[key] = (shape, dtype)
            # Input parameter (prefixed with $)
            elif key.startswith('$'):
                key = key[1:]
                input_params[key] = value
            # Regular parameter
            else:
                params[key] = self._parse_param_value(value)

        return Operator(type=op_type,
                        name=op_name,
                        input_count=input_count,
                        output_count=output_count,
                        inputs=inputs,
                        outputs=outputs,
                        params=params,
                        weights=weights,
                        input_params=input_params,
                        shape_params=shape_params)

    def _parse_weight_spec(self, spec: str) -> Tuple[List[int], str]:
        """
        Parse weight specification like '(16,12,3,3)f32'
        
        Returns:
            Tuple of (shape, dtype)
        """
        # Match pattern like (16,12,3,3)f32 or (256)f32
        match = re.match(r'\(([0-9,]+)\)(\w+)', spec)
        if not match:
            raise ValueError(f"Invalid weight spec: {spec}")

        shape_str, dtype = match.groups()
        shape = [int(d) for d in shape_str.split(',')]

        return shape, dtype

    def _parse_shape(self, shape_str: str) -> Tuple[List[int], str]:
        """
        Parse shape string like '(1,3,224,224)f32'
        Shape parameters always include dtype specification
        
        Returns:
            Tuple of (shape, dtype)
        """
        import re
        # Match pattern like (1,3,36,36)f32
        match = re.match(r'^\(([0-9,\s]+)\)([a-z0-9]+)$', shape_str)
        if not match:
            raise ValueError(
                f"Invalid shape spec: {shape_str}, expected format like (1,3,36,36)f32"
            )

        shape_part = match.group(1)
        dtype = match.group(2)
        shape = [int(d.strip()) for d in shape_part.split(',') if d.strip()]
        return (shape, dtype)

    def _parse_param_value(self, value: str) -> Any:
        """Parse parameter value, handling different types"""
        # Boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'

        # None/null
        if value.lower() in ('none', 'null'):
            return None

        # Tuple/list (e.g., (1,1) or [1,1])
        if value.startswith('(') and value.endswith(')'):
            inner = value[1:-1]
            if not inner:
                return ()
            return tuple(
                self._parse_param_value(v.strip()) for v in inner.split(','))

        if value.startswith('[') and value.endswith(']'):
            inner = value[1:-1]
            if not inner:
                return []
            return [
                self._parse_param_value(v.strip()) for v in inner.split(',')
            ]

        # Number
        try:
            if '.' in value or 'e' in value.lower():
                return float(value)
            else:
                return int(value)
        except ValueError:
            pass

        # String
        return value.strip('"\'')

    def parse_bin(self, bin_path: str) -> None:
        """
        Parse PNNX bin file (zip archive containing weight binaries)
        
        Args:
            bin_path: Path to .pnnx.bin file
        """
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Bin file not found: {bin_path}")

        with zipfile.ZipFile(bin_path, 'r') as archive:
            # List all files in archive
            file_list = archive.namelist()

            # Load weights for each operator
            for op in self.operators:
                for weight_name, (shape, dtype) in op.weights.items():
                    # Weight file name format: {operator_name}.{weight_name}
                    weight_file = f"{op.name}.{weight_name}"

                    if weight_file in file_list:
                        data = archive.read(weight_file)
                        np_dtype = self._convert_dtype(dtype)
                        weight_array = np.frombuffer(
                            data, dtype=np_dtype).reshape(shape)

                        # Store with full qualified name
                        self.weights_data[
                            f"{op.name}.{weight_name}"] = weight_array

    def _convert_dtype(self, dtype_str: str) -> np.dtype:
        """Convert PNNX dtype string to numpy dtype"""
        dtype_map = {
            'f32': np.float32,
            'f64': np.float64,
            'f16': np.float16,
            'i32': np.int32,
            'i64': np.int64,
            'i16': np.int16,
            'i8': np.int8,
            'u8': np.uint8,
            'bool': np.bool_,
        }

        if dtype_str not in dtype_map:
            raise ValueError(f"Unknown dtype: {dtype_str}")

        return dtype_map[dtype_str]

    def load(self, param_path: str, bin_path: Optional[str] = None) -> None:
        """
        Load PNNX model from param and bin files
        
        Args:
            param_path: Path to .pnnx.param file
            bin_path: Path to .pnnx.bin file (optional, inferred from param_path if not provided)
        """
        self.parse_param(param_path)

        if bin_path is None:
            # Infer bin path from param path
            bin_path = param_path.replace('.param', '.bin')

        if os.path.exists(bin_path):
            self.parse_bin(bin_path)

    def get_operator(self, name: str) -> Optional[Operator]:
        """Get operator by name"""
        for op in self.operators:
            if op.name == name:
                return op
        return None

    def get_weight(self, operator_name: str,
                   weight_name: str) -> Optional[np.ndarray]:
        """Get weight data by operator name and weight name"""
        key = f"{operator_name}.{weight_name}"
        return self.weights_data.get(key)

    def print_summary(self) -> None:
        """Print a summary of the parsed model"""
        print(f"PNNX Model Summary")
        print(f"=" * 80)
        print(f"Operator count: {self.operator_count}")
        print(f"Operand count: {self.operand_count}")
        print(f"Loaded weights: {len(self.weights_data)}")
        print()

        print(f"Operators:")
        print(f"-" * 80)
        for op in self.operators:
            print(f"  {op.type:30s} {op.name:30s}")
            if op.inputs:
                print(f"    Inputs:  {', '.join(op.inputs)}")
            if op.outputs:
                print(f"    Outputs: {', '.join(op.outputs)}")
            if op.params:
                print(f"    Params:  {op.params}")
            if op.weights:
                for weight_name, (shape, dtype) in op.weights.items():
                    print(f"    Weight:  {weight_name} {shape} {dtype}")
            print()

    def to_dict(self) -> Dict[str, Any]:
        """Convert parsed model to dictionary"""
        return {
            'operator_count':
            self.operator_count,
            'operand_count':
            self.operand_count,
            'operators': [{
                'type': op.type,
                'name': op.name,
                'inputs': op.inputs,
                'outputs': op.outputs,
                'params': op.params,
                'weights': {
                    name: {
                        'shape': shape,
                        'dtype': dtype
                    }
                    for name, (shape, dtype) in op.weights.items()
                },
                'input_params': op.input_params,
                'shape_params': op.shape_params,
            } for op in self.operators],
            'operands': {
                name: {
                    'name': operand.name,
                    'shape': operand.shape,
                    'dtype': operand.dtype,
                    'producer': operand.producer,
                    'consumers': operand.consumers,
                }
                for name, operand in self.operands.items()
            }
        }
