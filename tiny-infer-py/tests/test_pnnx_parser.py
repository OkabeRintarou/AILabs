"""
Unit tests for PNNX Parser using pytest
"""

import pytest
import os
import sys
import tempfile
import zipfile
import numpy as np

# Add parent directory to path to import pnnx_parser
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnnx_parser import PNNXParser, Operator, Operand


class TestOperatorDataclass:
    """Test Operator dataclass"""

    def test_operator_creation(self):
        """Test creating an Operator instance"""
        op = Operator(type='nn.Conv2d',
                      name='conv_0',
                      input_count=1,
                      output_count=1,
                      inputs=['0'],
                      outputs=['1'],
                      params={'stride': (1, 1)},
                      weights={'weight': ([16, 12, 3, 3], 'f32')},
                      input_params={},
                      shape_params={})

        assert op.type == 'nn.Conv2d'
        assert op.name == 'conv_0'
        assert op.input_count == 1
        assert op.output_count == 1
        assert op.inputs == ['0']
        assert op.outputs == ['1']
        assert op.params['stride'] == (1, 1)
        assert op.weights['weight'] == ([16, 12, 3, 3], 'f32')

    def test_operator_repr(self):
        """Test Operator string representation"""
        op = Operator(type='nn.ReLU',
                      name='relu_0',
                      input_count=1,
                      output_count=1,
                      inputs=['x'],
                      outputs=['y'])

        repr_str = repr(op)
        assert 'nn.ReLU' in repr_str
        assert 'relu_0' in repr_str
        assert "['x']" in repr_str
        assert "['y']" in repr_str


class TestOperandDataclass:
    """Test Operand dataclass"""

    def test_operand_creation(self):
        """Test creating an Operand instance"""
        operand = Operand(name='tensor_0',
                          shape=[1, 3, 224, 224],
                          dtype='f32',
                          producer='input',
                          consumers=['conv_0'])

        assert operand.name == 'tensor_0'
        assert operand.shape == [1, 3, 224, 224]
        assert operand.dtype == 'f32'
        assert operand.producer == 'input'
        assert operand.consumers == ['conv_0']

    def test_operand_defaults(self):
        """Test Operand default values"""
        operand = Operand(name='tensor_1')

        assert operand.name == 'tensor_1'
        assert operand.shape is None
        assert operand.dtype is None
        assert operand.producer is None
        assert operand.consumers == []


class TestPNNXParserInit:
    """Test PNNXParser initialization"""

    def test_parser_init(self):
        """Test parser initialization"""
        parser = PNNXParser()

        assert parser.operators == []
        assert parser.operands == {}
        assert parser.operator_count == 0
        assert parser.operand_count == 0
        assert parser.weights_data == {}
        assert parser.MAGIC_NUMBER == 7767517


class TestParseParamValue:
    """Test _parse_param_value method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

    def test_parse_boolean_true(self):
        """Test parsing boolean true values"""
        assert self.parser._parse_param_value('true') is True
        assert self.parser._parse_param_value('True') is True
        assert self.parser._parse_param_value('TRUE') is True

    def test_parse_boolean_false(self):
        """Test parsing boolean false values"""
        assert self.parser._parse_param_value('false') is False
        assert self.parser._parse_param_value('False') is False
        assert self.parser._parse_param_value('FALSE') is False

    def test_parse_none(self):
        """Test parsing None/null values"""
        assert self.parser._parse_param_value('none') is None
        assert self.parser._parse_param_value('None') is None
        assert self.parser._parse_param_value('null') is None

    def test_parse_integer(self):
        """Test parsing integer values"""
        assert self.parser._parse_param_value('42') == 42
        assert self.parser._parse_param_value('0') == 0
        assert self.parser._parse_param_value('-10') == -10

    def test_parse_float(self):
        """Test parsing float values"""
        assert self.parser._parse_param_value('3.14') == 3.14
        assert self.parser._parse_param_value('1.5e-3') == 1.5e-3
        assert self.parser._parse_param_value('-0.5') == -0.5

    def test_parse_tuple(self):
        """Test parsing tuple values"""
        assert self.parser._parse_param_value('(1,2)') == (1, 2)
        assert self.parser._parse_param_value('(1,1)') == (1, 1)
        assert self.parser._parse_param_value('()') == ()

    def test_parse_list(self):
        """Test parsing list values"""
        assert self.parser._parse_param_value('[1,2,3]') == [1, 2, 3]
        assert self.parser._parse_param_value('[1,1]') == [1, 1]
        assert self.parser._parse_param_value('[]') == []

    def test_parse_string(self):
        """Test parsing string values"""
        assert self.parser._parse_param_value('hello') == 'hello'
        assert self.parser._parse_param_value('"world"') == 'world'
        assert self.parser._parse_param_value("'test'") == 'test'


class TestParseWeightSpec:
    """Test _parse_weight_spec method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

    def test_parse_4d_weight(self):
        """Test parsing 4D weight specification"""
        shape, dtype = self.parser._parse_weight_spec('(16,12,3,3)f32')
        assert shape == [16, 12, 3, 3]
        assert dtype == 'f32'

    def test_parse_1d_weight(self):
        """Test parsing 1D weight specification"""
        shape, dtype = self.parser._parse_weight_spec('(256)f32')
        assert shape == [256]
        assert dtype == 'f32'

    def test_parse_different_dtypes(self):
        """Test parsing different data types"""
        shape, dtype = self.parser._parse_weight_spec('(10)f16')
        assert dtype == 'f16'

        shape, dtype = self.parser._parse_weight_spec('(10)i32')
        assert dtype == 'i32'

    def test_parse_invalid_spec(self):
        """Test parsing invalid weight specification"""
        with pytest.raises(ValueError, match="Invalid weight spec"):
            self.parser._parse_weight_spec('invalid')


class TestParseShape:
    """Test _parse_shape method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

    def test_parse_shape_with_dtype_f32(self):
        """Test parsing shape with f32 dtype"""
        shape, dtype = self.parser._parse_shape('(1,3,224,224)f32')
        assert shape == [1, 3, 224, 224]
        assert dtype == 'f32'

    def test_parse_shape_with_dtype_i32(self):
        """Test parsing shape with i32 dtype"""
        shape, dtype = self.parser._parse_shape('(1,7,4,4)i32')
        assert shape == [1, 7, 4, 4]
        assert dtype == 'i32'

    def test_parse_shape_1d(self):
        """Test parsing 1D shape"""
        shape, dtype = self.parser._parse_shape('(256)f32')
        assert shape == [256]
        assert dtype == 'f32'

    def test_parse_shape_with_dtype_f64(self):
        """Test parsing shape with f64 dtype"""
        shape, dtype = self.parser._parse_shape('(16,12,3,3)f64')
        assert shape == [16, 12, 3, 3]
        assert dtype == 'f64'

    def test_parse_shape_invalid_format(self):
        """Test parsing invalid shape format (missing dtype)"""
        with pytest.raises(ValueError, match="Invalid shape spec"):
            self.parser._parse_shape('(1,3,224,224)')

    def test_parse_shape_invalid_brackets(self):
        """Test parsing with square brackets (not supported)"""
        with pytest.raises(ValueError, match="Invalid shape spec"):
            self.parser._parse_shape('[1,3,224,224]f32')


class TestConvertDtype:
    """Test _convert_dtype method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

    def test_convert_float_dtypes(self):
        """Test converting float data types"""
        assert self.parser._convert_dtype('f32') == np.float32
        assert self.parser._convert_dtype('f64') == np.float64
        assert self.parser._convert_dtype('f16') == np.float16

    def test_convert_int_dtypes(self):
        """Test converting integer data types"""
        assert self.parser._convert_dtype('i32') == np.int32
        assert self.parser._convert_dtype('i64') == np.int64
        assert self.parser._convert_dtype('i16') == np.int16
        assert self.parser._convert_dtype('i8') == np.int8

    def test_convert_uint_dtype(self):
        """Test converting unsigned integer data type"""
        assert self.parser._convert_dtype('u8') == np.uint8

    def test_convert_bool_dtype(self):
        """Test converting boolean data type"""
        assert self.parser._convert_dtype('bool') == np.bool_

    def test_convert_unknown_dtype(self):
        """Test converting unknown data type"""
        with pytest.raises(ValueError, match="Unknown dtype"):
            self.parser._convert_dtype('unknown')


class TestParseOperatorLine:
    """Test _parse_operator_line method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

    def test_parse_simple_operator(self):
        """Test parsing simple operator line"""
        line = "pnnx.Input input 0 1 0"
        op = self.parser._parse_operator_line(line)

        assert op.type == 'pnnx.Input'
        assert op.name == 'input'
        assert op.input_count == 0
        assert op.output_count == 1
        assert op.inputs == []
        assert op.outputs == ['0']

    def test_parse_operator_with_params(self):
        """Test parsing operator with parameters"""
        line = "nn.Conv2d conv_0 1 1 0 1 stride=(1,1) padding=(0,0) groups=1"
        op = self.parser._parse_operator_line(line)

        assert op.type == 'nn.Conv2d'
        assert op.name == 'conv_0'
        assert op.inputs == ['0']
        assert op.outputs == ['1']
        assert op.params['stride'] == (1, 1)
        assert op.params['padding'] == (0, 0)
        assert op.params['groups'] == 1

    def test_parse_operator_with_weights(self):
        """Test parsing operator with weight parameters"""
        line = "nn.Conv2d conv_0 1 1 0 1 @weight=(16,12,3,3)f32 @bias=(16)f32"
        op = self.parser._parse_operator_line(line)

        assert 'weight' in op.weights
        assert op.weights['weight'] == ([16, 12, 3, 3], 'f32')
        assert 'bias' in op.weights
        assert op.weights['bias'] == ([16], 'f32')

    def test_parse_operator_with_shape_params(self):
        """Test parsing operator with shape parameters"""
        line = "nn.Conv2d conv_0 1 1 0 1 #input_shape=(1,3,224,224)f32"
        op = self.parser._parse_operator_line(line)

        assert 'input_shape' in op.shape_params
        assert op.shape_params['input_shape'] == ([1, 3, 224, 224], 'f32')

    def test_parse_operator_with_input_params(self):
        """Test parsing operator with input parameters"""
        line = "torch.select select_0 1 1 0 1 $input=x dim=0"
        op = self.parser._parse_operator_line(line)

        assert 'input' in op.input_params
        assert op.input_params['input'] == 'x'
        assert op.params['dim'] == 0

    def test_parse_invalid_operator_line(self):
        """Test parsing invalid operator line"""
        with pytest.raises(ValueError, match="Invalid operator line"):
            self.parser._parse_operator_line("invalid")


class TestParseParam:
    """Test parse_param method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Cleanup after each test"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_parse_valid_param_file(self):
        """Test parsing valid param file"""
        param_content = """7767517
4 3
pnnx.Input input 0 1 0
nn.Conv2d conv_0 1 1 0 1 stride=(1,1) @weight=(16,12,3,3)f32
nn.ReLU relu_0 1 1 1 2
pnnx.Output output 1 0 2
"""
        param_path = os.path.join(self.temp_dir, 'test.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        self.parser.parse_param(param_path)

        assert self.parser.operator_count == 4
        assert self.parser.operand_count == 3
        assert len(self.parser.operators) == 4
        assert len(self.parser.operands) == 3

    def test_parse_empty_file(self):
        """Test parsing empty param file"""
        param_path = os.path.join(self.temp_dir, 'empty.pnnx.param')
        with open(param_path, 'w') as f:
            f.write('')

        with pytest.raises(ValueError, match="Empty param file"):
            self.parser.parse_param(param_path)

    def test_parse_invalid_magic_number(self):
        """Test parsing file with invalid magic number"""
        param_content = """123456
4 3
"""
        param_path = os.path.join(self.temp_dir, 'invalid.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        with pytest.raises(ValueError, match="Invalid magic number"):
            self.parser.parse_param(param_path)

    def test_operand_graph_construction(self):
        """Test that operand graph is correctly constructed"""
        param_content = """7767517
3 2
pnnx.Input input 0 1 0
nn.Conv2d conv_0 1 1 0 1
pnnx.Output output 1 0 1
"""
        param_path = os.path.join(self.temp_dir, 'graph.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        self.parser.parse_param(param_path)

        # Check operand '0'
        assert '0' in self.parser.operands
        assert self.parser.operands['0'].producer == 'input'
        assert 'conv_0' in self.parser.operands['0'].consumers

        # Check operand '1'
        assert '1' in self.parser.operands
        assert self.parser.operands['1'].producer == 'conv_0'
        assert 'output' in self.parser.operands['1'].consumers


class TestParseBin:
    """Test parse_bin method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Cleanup after each test"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_parse_bin_file(self):
        """Test parsing bin file with weights"""
        # First create param file
        param_content = """7767517
2 1
pnnx.Input input 0 1 0
nn.Conv2d conv_0 1 1 0 1 @weight=(2,3,2,2)f32 @bias=(2)f32
"""
        param_path = os.path.join(self.temp_dir, 'test.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        # Create bin file
        bin_path = os.path.join(self.temp_dir, 'test.pnnx.bin')
        weight_data = np.random.randn(2, 3, 2, 2).astype(np.float32)
        bias_data = np.random.randn(2).astype(np.float32)

        with zipfile.ZipFile(bin_path, 'w', zipfile.ZIP_STORED) as zf:
            zf.writestr('conv_0.weight', weight_data.tobytes())
            zf.writestr('conv_0.bias', bias_data.tobytes())

        # Parse
        self.parser.parse_param(param_path)
        self.parser.parse_bin(bin_path)

        # Verify
        assert 'conv_0.weight' in self.parser.weights_data
        assert 'conv_0.bias' in self.parser.weights_data
        assert self.parser.weights_data['conv_0.weight'].shape == (2, 3, 2, 2)
        assert self.parser.weights_data['conv_0.bias'].shape == (2, )

    def test_parse_nonexistent_bin_file(self):
        """Test parsing non-existent bin file"""
        with pytest.raises(FileNotFoundError):
            self.parser.parse_bin('/nonexistent/file.bin')


class TestLoad:
    """Test load method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Cleanup after each test"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_param_only(self):
        """Test loading param file only"""
        param_content = """7767517
2 1
pnnx.Input input 0 1 0
pnnx.Output output 1 0 0
"""
        param_path = os.path.join(self.temp_dir, 'test.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        self.parser.load(param_path)

        assert self.parser.operator_count == 2
        assert len(self.parser.weights_data) == 0

    def test_load_with_explicit_bin_path(self):
        """Test loading with explicit bin path"""
        param_content = """7767517
2 1
pnnx.Input input 0 1 0
nn.Linear linear_0 1 1 0 1 @weight=(10,20)f32
"""
        param_path = os.path.join(self.temp_dir, 'model.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        bin_path = os.path.join(self.temp_dir, 'model.pnnx.bin')
        weight_data = np.random.randn(10, 20).astype(np.float32)

        with zipfile.ZipFile(bin_path, 'w', zipfile.ZIP_STORED) as zf:
            zf.writestr('linear_0.weight', weight_data.tobytes())

        self.parser.load(param_path, bin_path)

        assert 'linear_0.weight' in self.parser.weights_data

    def test_load_infers_bin_path(self):
        """Test that load infers bin path from param path"""
        param_content = """7767517
2 1
pnnx.Input input 0 1 0
nn.Linear linear_0 1 1 0 1 @weight=(5,10)f32
"""
        param_path = os.path.join(self.temp_dir, 'auto.pnnx.param')
        bin_path = os.path.join(self.temp_dir, 'auto.pnnx.bin')

        with open(param_path, 'w') as f:
            f.write(param_content)

        weight_data = np.random.randn(5, 10).astype(np.float32)
        with zipfile.ZipFile(bin_path, 'w', zipfile.ZIP_STORED) as zf:
            zf.writestr('linear_0.weight', weight_data.tobytes())

        self.parser.load(param_path)  # No explicit bin_path

        assert 'linear_0.weight' in self.parser.weights_data


class TestGetOperator:
    """Test get_operator method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.parser.operators = [
            Operator('nn.Conv2d', 'conv_0', 1, 1, ['0'], ['1']),
            Operator('nn.ReLU', 'relu_0', 1, 1, ['1'], ['2']),
        ]

    def test_get_existing_operator(self):
        """Test getting an existing operator"""
        op = self.parser.get_operator('conv_0')
        assert op is not None
        assert op.name == 'conv_0'
        assert op.type == 'nn.Conv2d'

    def test_get_nonexistent_operator(self):
        """Test getting a non-existent operator"""
        op = self.parser.get_operator('nonexistent')
        assert op is None


class TestGetWeight:
    """Test get_weight method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.parser.weights_data = {
            'conv_0.weight': np.ones((16, 12, 3, 3), dtype=np.float32),
            'conv_0.bias': np.zeros((16, ), dtype=np.float32),
        }

    def test_get_existing_weight(self):
        """Test getting an existing weight"""
        weight = self.parser.get_weight('conv_0', 'weight')
        assert weight is not None
        assert weight.shape == (16, 12, 3, 3)

    def test_get_nonexistent_weight(self):
        """Test getting a non-existent weight"""
        weight = self.parser.get_weight('conv_0', 'nonexistent')
        assert weight is None


class TestToDict:
    """Test to_dict method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.parser.operator_count = 2
        self.parser.operand_count = 2
        self.parser.operators = [
            Operator(type='nn.Conv2d',
                     name='conv_0',
                     input_count=1,
                     output_count=1,
                     inputs=['0'],
                     outputs=['1'],
                     params={'stride': (1, 1)},
                     weights={'weight': ([16, 12, 3, 3], 'f32')})
        ]
        self.parser.operands = {
            '0': Operand('0', producer='input', consumers=['conv_0'])
        }

    def test_to_dict_structure(self):
        """Test to_dict returns correct structure"""
        result = self.parser.to_dict()

        assert 'operator_count' in result
        assert 'operand_count' in result
        assert 'operators' in result
        assert 'operands' in result

        assert result['operator_count'] == 2
        assert result['operand_count'] == 2
        assert len(result['operators']) == 1
        assert len(result['operands']) == 1

    def test_to_dict_operator_content(self):
        """Test to_dict operator content"""
        result = self.parser.to_dict()

        op = result['operators'][0]
        assert op['type'] == 'nn.Conv2d'
        assert op['name'] == 'conv_0'
        assert op['inputs'] == ['0']
        assert op['outputs'] == ['1']
        assert op['params']['stride'] == (1, 1)
        assert op['weights']['weight']['shape'] == [16, 12, 3, 3]
        assert op['weights']['weight']['dtype'] == 'f32'

    def test_to_dict_operand_content(self):
        """Test to_dict operand content"""
        result = self.parser.to_dict()

        operand = result['operands']['0']
        assert operand['name'] == '0'
        assert operand['producer'] == 'input'
        assert operand['consumers'] == ['conv_0']


class TestPrintSummary:
    """Test print_summary method"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()
        self.parser.operator_count = 1
        self.parser.operand_count = 1
        self.parser.operators = [
            Operator(type='nn.Conv2d',
                     name='conv_0',
                     input_count=1,
                     output_count=1,
                     inputs=['0'],
                     outputs=['1'],
                     params={'stride': (1, 1)},
                     weights={'weight': ([16, 12, 3, 3], 'f32')})
        ]

    def test_print_summary_no_error(self, capsys):
        """Test print_summary runs without error"""
        self.parser.print_summary()

        captured = capsys.readouterr()
        assert 'PNNX Model Summary' in captured.out
        assert 'Operator count: 1' in captured.out
        assert 'nn.Conv2d' in captured.out
        assert 'conv_0' in captured.out


class TestIntegration:
    """Integration tests with real files"""

    def setup_method(self):
        """Setup for each test"""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Cleanup after each test"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_full_workflow(self):
        """Test complete workflow: parse param + bin, access data"""
        # Create param file
        param_content = """7767517
4 3
pnnx.Input input 0 1 0
nn.Conv2d conv_0 1 1 0 1 stride=(1,1) padding=(0,0) @weight=(16,12,3,3)f32 @bias=(16)f32
nn.ReLU relu_0 1 1 1 2
pnnx.Output output 1 0 2
"""
        param_path = os.path.join(self.temp_dir, 'model.pnnx.param')
        with open(param_path, 'w') as f:
            f.write(param_content)

        # Create bin file
        bin_path = os.path.join(self.temp_dir, 'model.pnnx.bin')
        weight_data = np.random.randn(16, 12, 3, 3).astype(np.float32)
        bias_data = np.random.randn(16).astype(np.float32)

        with zipfile.ZipFile(bin_path, 'w', zipfile.ZIP_STORED) as zf:
            zf.writestr('conv_0.weight', weight_data.tobytes())
            zf.writestr('conv_0.bias', bias_data.tobytes())

        # Parse
        parser = PNNXParser()
        parser.load(param_path, bin_path)

        # Verify structure
        assert parser.operator_count == 4
        assert parser.operand_count == 3
        assert len(parser.operators) == 4

        # Verify operators
        conv_op = parser.get_operator('conv_0')
        assert conv_op is not None
        assert conv_op.type == 'nn.Conv2d'
        assert conv_op.params['stride'] == (1, 1)

        # Verify weights
        weight = parser.get_weight('conv_0', 'weight')
        bias = parser.get_weight('conv_0', 'bias')
        assert weight.shape == (16, 12, 3, 3)
        assert bias.shape == (16, )

        # Verify graph
        assert '0' in parser.operands
        assert parser.operands['0'].producer == 'input'
        assert 'conv_0' in parser.operands['0'].consumers

        # Verify to_dict
        model_dict = parser.to_dict()
        assert model_dict['operator_count'] == 4
        assert len(model_dict['operators']) == 4


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])


class TestYOLOv5RealModel:
    """Test parsing real YOLOv5s model from production PNNX file"""

    def setup_method(self):
        """Setup for each test"""
        self.parser = PNNXParser()

        self.yolov5_param_content = """7767517
142 141
pnnx.Input               pnnx_input_0             0 1 0 #0=(8,3,640,640)f32
nn.Conv2d                model.0.conv             1 1 0 1 bias=True dilation=(1,1) groups=1 in_channels=3 kernel_size=(6,6) out_channels=32 padding=(2,2) padding_mode=zeros stride=(2,2) @bias=(32)f32 @weight=(32,3,6,6)f32 #0=(8,3,640,640)f32 #1=(8,32,320,320)f32
nn.SiLU                  model.0.act              1 1 1 2 #1=(8,32,320,320)f32 #2=(8,32,320,320)f32
nn.Conv2d                model.1.conv             1 1 2 3 bias=True dilation=(1,1) groups=1 in_channels=32 kernel_size=(3,3) out_channels=64 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(64)f32 @weight=(64,32,3,3)f32 #2=(8,32,320,320)f32 #3=(8,64,160,160)f32
nn.SiLU                  model.1.act              1 1 3 4 #3=(8,64,160,160)f32 #4=(8,64,160,160)f32
nn.Conv2d                model.2.cv1.conv         1 1 4 5 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=32 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(32)f32 @weight=(32,64,1,1)f32 #4=(8,64,160,160)f32 #5=(8,32,160,160)f32
nn.SiLU                  model.2.cv1.act          1 1 5 6 #5=(8,32,160,160)f32 #6=(8,32,160,160)f32
nn.Conv2d                model.2.m.0.cv1.conv     1 1 6 7 bias=True dilation=(1,1) groups=1 in_channels=32 kernel_size=(1,1) out_channels=32 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(32)f32 @weight=(32,32,1,1)f32 #6=(8,32,160,160)f32 #7=(8,32,160,160)f32
nn.SiLU                  model.2.m.0.cv1.act      1 1 7 8 #7=(8,32,160,160)f32 #8=(8,32,160,160)f32
nn.Conv2d                model.2.m.0.cv2.conv     1 1 8 9 bias=True dilation=(1,1) groups=1 in_channels=32 kernel_size=(3,3) out_channels=32 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(32)f32 @weight=(32,32,3,3)f32 #8=(8,32,160,160)f32 #9=(8,32,160,160)f32
nn.SiLU                  model.2.m.0.cv2.act      1 1 9 10 #9=(8,32,160,160)f32 #10=(8,32,160,160)f32
pnnx.Expression          pnnx_expr_24             2 1 6 10 11 expr=add(@0,@1) #6=(8,32,160,160)f32 #10=(8,32,160,160)f32 #11=(8,32,160,160)f32
nn.Conv3d                model.3.cv2.conv         1 1 4 12 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=32 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(32)f32 @weight=(32,64,1,1)f32 #4=(8,64,160,160)f32 #12=(8,32,160,160)f32
nn.SiLU                  model.2.cv2.act          1 1 12 13 #12=(8,32,160,160)f32 #13=(8,32,160,160)f32
torch.cat                torch.cat_0              2 1 11 13 14 dim=1 #11=(8,32,160,160)f32 #13=(8,32,160,160)f32 #14=(8,64,160,160)f32
nn.Conv2d                model.2.cv3.conv         1 1 14 15 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,1,1)f32 #14=(8,64,160,160)f32 #15=(8,64,160,160)f32
nn.SiLU                  model.2.cv3.act          1 1 15 16 #15=(8,64,160,160)f32 #16=(8,64,160,160)f32
nn.Conv2d                model.3.conv             1 1 16 17 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(128)f32 @weight=(128,64,3,3)f32 #16=(8,64,160,160)f32 #17=(8,128,80,80)f32
nn.SiLU                  model.3.act              1 1 17 18 #17=(8,128,80,80)f32 #18=(8,128,80,80)f32
nn.Conv2d                model.4.cv1.conv         1 1 18 19 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,128,1,1)f32 #18=(8,128,80,80)f32 #19=(8,64,80,80)f32
nn.SiLU                  model.4.cv1.act          1 1 19 20 #19=(8,64,80,80)f32 #20=(8,64,80,80)f32
nn.Conv2d                model.4.m.0.cv1.conv     1 1 20 21 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,1,1)f32 #20=(8,64,80,80)f32 #21=(8,64,80,80)f32
nn.SiLU                  model.4.m.0.cv1.act      1 1 21 22 #21=(8,64,80,80)f32 #22=(8,64,80,80)f32
nn.Conv2d                model.4.m.0.cv2.conv     1 1 22 23 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(3,3) out_channels=64 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,3,3)f32 #22=(8,64,80,80)f32 #23=(8,64,80,80)f32
nn.SiLU                  model.4.m.0.cv2.act      1 1 23 24 #23=(8,64,80,80)f32 #24=(8,64,80,80)f32
pnnx.Expression          pnnx_expr_21             2 1 20 24 25 expr=add(@0,@1) #20=(8,64,80,80)f32 #24=(8,64,80,80)f32 #25=(8,64,80,80)f32
nn.Conv2d                model.4.m.1.cv1.conv     1 1 25 26 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,1,1)f32 #25=(8,64,80,80)f32 #26=(8,64,80,80)f32
nn.SiLU                  model.4.m.1.cv1.act      1 1 26 27 #26=(8,64,80,80)f32 #27=(8,64,80,80)f32
nn.Conv2d                model.4.m.1.cv2.conv     1 1 27 28 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(3,3) out_channels=64 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,3,3)f32 #27=(8,64,80,80)f32 #28=(8,64,80,80)f32
nn.SiLU                  model.4.m.1.cv2.act      1 1 28 29 #28=(8,64,80,80)f32 #29=(8,64,80,80)f32
pnnx.Expression          pnnx_expr_19             2 1 25 29 30 expr=add(@0,@1) #25=(8,64,80,80)f32 #29=(8,64,80,80)f32 #30=(8,64,80,80)f32
nn.Conv2d                model.4.cv2.conv         1 1 18 31 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,128,1,1)f32 #18=(8,128,80,80)f32 #31=(8,64,80,80)f32
nn.SiLU                  model.4.cv2.act          1 1 31 32 #31=(8,64,80,80)f32 #32=(8,64,80,80)f32
torch.cat                torch.cat_1              2 1 30 32 33 dim=1 #30=(8,64,80,80)f32 #32=(8,64,80,80)f32 #33=(8,128,80,80)f32
nn.Conv2d                model.4.cv3.conv         1 1 33 34 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #33=(8,128,80,80)f32 #34=(8,128,80,80)f32
nn.SiLU                  model.4.cv3.act          1 1 34 35 #34=(8,128,80,80)f32 #35=(8,128,80,80)f32
nn.Conv2d                model.5.conv             1 1 35 36 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=256 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(256)f32 @weight=(256,128,3,3)f32 #35=(8,128,80,80)f32 #36=(8,256,40,40)f32
nn.SiLU                  model.5.act              1 1 36 37 #36=(8,256,40,40)f32 #37=(8,256,40,40)f32
nn.Conv2d                model.6.cv1.conv         1 1 37 38 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,256,1,1)f32 #37=(8,256,40,40)f32 #38=(8,128,40,40)f32
nn.SiLU                  model.6.cv1.act          1 1 38 39 #38=(8,128,40,40)f32 #39=(8,128,40,40)f32
nn.Conv2d                model.6.m.0.cv1.conv     1 1 39 40 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #39=(8,128,40,40)f32 #40=(8,128,40,40)f32
nn.SiLU                  model.6.m.0.cv1.act      1 1 40 41 #40=(8,128,40,40)f32 #41=(8,128,40,40)f32
nn.Conv2d                model.6.m.0.cv2.conv     1 1 41 42 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,3,3)f32 #41=(8,128,40,40)f32 #42=(8,128,40,40)f32
nn.SiLU                  model.6.m.0.cv2.act      1 1 42 43 #42=(8,128,40,40)f32 #43=(8,128,40,40)f32
pnnx.Expression          pnnx_expr_16             2 1 39 43 44 expr=add(@0,@1) #39=(8,128,40,40)f32 #43=(8,128,40,40)f32 #44=(8,128,40,40)f32
nn.Conv2d                model.6.m.1.cv1.conv     1 1 44 45 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #44=(8,128,40,40)f32 #45=(8,128,40,40)f32
nn.SiLU                  model.6.m.1.cv1.act      1 1 45 46 #45=(8,128,40,40)f32 #46=(8,128,40,40)f32
nn.Conv2d                model.6.m.1.cv2.conv     1 1 46 47 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,3,3)f32 #46=(8,128,40,40)f32 #47=(8,128,40,40)f32
nn.SiLU                  model.6.m.1.cv2.act      1 1 47 48 #47=(8,128,40,40)f32 #48=(8,128,40,40)f32
pnnx.Expression          pnnx_expr_14             2 1 44 48 49 expr=add(@0,@1) #44=(8,128,40,40)f32 #48=(8,128,40,40)f32 #49=(8,128,40,40)f32
nn.Conv2d                model.6.m.2.cv1.conv     1 1 49 50 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #49=(8,128,40,40)f32 #50=(8,128,40,40)f32
nn.SiLU                  model.6.m.2.cv1.act      1 1 50 51 #50=(8,128,40,40)f32 #51=(8,128,40,40)f32
nn.Conv2d                model.6.m.2.cv2.conv     1 1 51 52 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,3,3)f32 #51=(8,128,40,40)f32 #52=(8,128,40,40)f32
nn.SiLU                  model.6.m.2.cv2.act      1 1 52 53 #52=(8,128,40,40)f32 #53=(8,128,40,40)f32
pnnx.Expression          pnnx_expr_12             2 1 49 53 54 expr=add(@0,@1) #49=(8,128,40,40)f32 #53=(8,128,40,40)f32 #54=(8,128,40,40)f32
nn.Conv2d                model.6.cv2.conv         1 1 37 55 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,256,1,1)f32 #37=(8,256,40,40)f32 #55=(8,128,40,40)f32
nn.SiLU                  model.6.cv2.act          1 1 55 56 #55=(8,128,40,40)f32 #56=(8,128,40,40)f32
torch.cat                torch.cat_2              2 1 54 56 57 dim=1 #54=(8,128,40,40)f32 #56=(8,128,40,40)f32 #57=(8,256,40,40)f32
nn.Conv2d                model.6.cv3.conv         1 1 57 58 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,1,1)f32 #57=(8,256,40,40)f32 #58=(8,256,40,40)f32
nn.SiLU                  model.6.cv3.act          1 1 58 59 #58=(8,256,40,40)f32 #59=(8,256,40,40)f32
nn.Conv2d                model.7.conv             1 1 59 60 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(3,3) out_channels=512 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(512)f32 @weight=(512,256,3,3)f32 #59=(8,256,40,40)f32 #60=(8,512,20,20)f32
nn.SiLU                  model.7.act              1 1 60 61 #60=(8,512,20,20)f32 #61=(8,512,20,20)f32
nn.Conv2d                model.8.cv1.conv         1 1 61 62 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #61=(8,512,20,20)f32 #62=(8,256,20,20)f32
nn.SiLU                  model.8.cv1.act          1 1 62 63 #62=(8,256,20,20)f32 #63=(8,256,20,20)f32
nn.Conv2d                model.8.m.0.cv1.conv     1 1 63 64 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,1,1)f32 #63=(8,256,20,20)f32 #64=(8,256,20,20)f32
nn.SiLU                  model.8.m.0.cv1.act      1 1 64 65 #64=(8,256,20,20)f32 #65=(8,256,20,20)f32
nn.Conv2d                model.8.m.0.cv2.conv     1 1 65 66 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(3,3) out_channels=256 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,3,3)f32 #65=(8,256,20,20)f32 #66=(8,256,20,20)f32
nn.SiLU                  model.8.m.0.cv2.act      1 1 66 67 #66=(8,256,20,20)f32 #67=(8,256,20,20)f32
pnnx.Expression          pnnx_expr_9              2 1 63 67 68 expr=add(@0,@1) #63=(8,256,20,20)f32 #67=(8,256,20,20)f32 #68=(8,256,20,20)f32
nn.Conv2d                model.8.cv2.conv         1 1 61 69 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #61=(8,512,20,20)f32 #69=(8,256,20,20)f32
nn.SiLU                  model.8.cv2.act          1 1 69 70 #69=(8,256,20,20)f32 #70=(8,256,20,20)f32
torch.cat                torch.cat_3              2 1 68 70 71 dim=1 #68=(8,256,20,20)f32 #70=(8,256,20,20)f32 #71=(8,512,20,20)f32
nn.Conv2d                model.8.cv3.conv         1 1 71 72 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=512 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(512)f32 @weight=(512,512,1,1)f32 #71=(8,512,20,20)f32 #72=(8,512,20,20)f32
nn.SiLU                  model.8.cv3.act          1 1 72 73 #72=(8,512,20,20)f32 #73=(8,512,20,20)f32
nn.Conv2d                model.9.cv1.conv         1 1 73 74 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #73=(8,512,20,20)f32 #74=(8,256,20,20)f32
nn.SiLU                  model.9.cv1.act          1 1 74 75 #74=(8,256,20,20)f32 #75=(8,256,20,20)f32
nn.MaxPool2d             model.9.m                1 1 75 76 ceil_mode=False dilation=(1,1) kernel_size=(5,5) padding=(2,2) return_indices=False stride=(1,1) #75=(8,256,20,20)f32 #76=(8,256,20,20)f32
nn.MaxPool2d             pnnx_unique_0            1 1 76 77 ceil_mode=False dilation=(1,1) kernel_size=(5,5) padding=(2,2) return_indices=False stride=(1,1) #76=(8,256,20,20)f32 #77=(8,256,20,20)f32
nn.MaxPool2d             pnnx_unique_1            1 1 77 78 ceil_mode=False dilation=(1,1) kernel_size=(5,5) padding=(2,2) return_indices=False stride=(1,1) #77=(8,256,20,20)f32 #78=(8,256,20,20)f32
torch.cat                torch.cat_4              4 1 75 76 77 78 79 dim=1 #75=(8,256,20,20)f32 #76=(8,256,20,20)f32 #77=(8,256,20,20)f32 #78=(8,256,20,20)f32 #79=(8,1024,20,20)f32
nn.Conv2d                model.9.cv2.conv         1 1 79 80 bias=True dilation=(1,1) groups=1 in_channels=1024 kernel_size=(1,1) out_channels=512 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(512)f32 @weight=(512,1024,1,1)f32 #79=(8,1024,20,20)f32 #80=(8,512,20,20)f32
nn.SiLU                  model.9.cv2.act          1 1 80 81 #80=(8,512,20,20)f32 #81=(8,512,20,20)f32
nn.Conv2d                model.10.conv            1 1 81 82 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #81=(8,512,20,20)f32 #82=(8,256,20,20)f32
nn.SiLU                  model.10.act             1 1 82 83 #82=(8,256,20,20)f32 #83=(8,256,20,20)f32
nn.Upsample              model.11                 1 1 83 84 mode=nearest scale_factor=(2.000000e+00,2.000000e+00) size=None #83=(8,256,20,20)f32 #84=(8,256,40,40)f32
torch.cat                torch.cat_5              2 1 84 59 85 dim=1 #84=(8,256,40,40)f32 #59=(8,256,40,40)f32 #85=(8,512,40,40)f32
nn.Conv2d                model.13.cv1.conv        1 1 85 86 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,512,1,1)f32 #85=(8,512,40,40)f32 #86=(8,128,40,40)f32
nn.SiLU                  model.13.cv1.act         1 1 86 87 #86=(8,128,40,40)f32 #87=(8,128,40,40)f32
nn.Conv2d                model.13.m.0.cv1.conv    1 1 87 88 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #87=(8,128,40,40)f32 #88=(8,128,40,40)f32
nn.SiLU                  model.13.m.0.cv1.act     1 1 88 89 #88=(8,128,40,40)f32 #89=(8,128,40,40)f32
nn.Conv2d                model.13.m.0.cv2.conv    1 1 89 90 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,3,3)f32 #89=(8,128,40,40)f32 #90=(8,128,40,40)f32
nn.SiLU                  model.13.m.0.cv2.act     1 1 90 91 #90=(8,128,40,40)f32 #91=(8,128,40,40)f32
nn.Conv2d                model.13.cv2.conv        1 1 85 92 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,512,1,1)f32 #85=(8,512,40,40)f32 #92=(8,128,40,40)f32
nn.SiLU                  model.13.cv2.act         1 1 92 93 #92=(8,128,40,40)f32 #93=(8,128,40,40)f32
torch.cat                torch.cat_6              2 1 91 93 94 dim=1 #91=(8,128,40,40)f32 #93=(8,128,40,40)f32 #94=(8,256,40,40)f32
nn.Conv2d                model.13.cv3.conv        1 1 94 95 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,1,1)f32 #94=(8,256,40,40)f32 #95=(8,256,40,40)f32
nn.SiLU                  model.13.cv3.act         1 1 95 96 #95=(8,256,40,40)f32 #96=(8,256,40,40)f32
nn.Conv2d                model.14.conv            1 1 96 97 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,256,1,1)f32 #96=(8,256,40,40)f32 #97=(8,128,40,40)f32
nn.SiLU                  model.14.act             1 1 97 98 #97=(8,128,40,40)f32 #98=(8,128,40,40)f32
nn.Upsample              model.15                 1 1 98 99 mode=nearest scale_factor=(2.000000e+00,2.000000e+00) size=None #98=(8,128,40,40)f32 #99=(8,128,80,80)f32
torch.cat                torch.cat_7              2 1 99 35 100 dim=1 #99=(8,128,80,80)f32 #35=(8,128,80,80)f32 #100=(8,256,80,80)f32
nn.Conv2d                model.17.cv1.conv        1 1 100 101 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,256,1,1)f32 #100=(8,256,80,80)f32 #101=(8,64,80,80)f32
nn.SiLU                  model.17.cv1.act         1 1 101 102 #101=(8,64,80,80)f32 #102=(8,64,80,80)f32
nn.Conv2d                model.17.m.0.cv1.conv    1 1 102 103 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,1,1)f32 #102=(8,64,80,80)f32 #103=(8,64,80,80)f32
nn.SiLU                  model.17.m.0.cv1.act     1 1 103 104 #103=(8,64,80,80)f32 #104=(8,64,80,80)f32
nn.Conv2d                model.17.m.0.cv2.conv    1 1 104 105 bias=True dilation=(1,1) groups=1 in_channels=64 kernel_size=(3,3) out_channels=64 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,64,3,3)f32 #104=(8,64,80,80)f32 #105=(8,64,80,80)f32
nn.SiLU                  model.17.m.0.cv2.act     1 1 105 106 #105=(8,64,80,80)f32 #106=(8,64,80,80)f32
nn.Conv2d                model.17.cv2.conv        1 1 100 107 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=64 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(64)f32 @weight=(64,256,1,1)f32 #100=(8,256,80,80)f32 #107=(8,64,80,80)f32
nn.SiLU                  model.17.cv2.act         1 1 107 108 #107=(8,64,80,80)f32 #108=(8,64,80,80)f32
torch.cat                torch.cat_8              2 1 106 108 109 dim=1 #106=(8,64,80,80)f32 #108=(8,64,80,80)f32 #109=(8,128,80,80)f32
nn.Conv2d                model.17.cv3.conv        1 1 109 110 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #109=(8,128,80,80)f32 #110=(8,128,80,80)f32
nn.SiLU                  model.17.cv3.act         1 1 110 111 #110=(8,128,80,80)f32 #111=(8,128,80,80)f32
nn.Conv2d                model.18.conv            1 1 111 112 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(128)f32 @weight=(128,128,3,3)f32 #111=(8,128,80,80)f32 #112=(8,128,40,40)f32
nn.SiLU                  model.18.act             1 1 112 113 #112=(8,128,40,40)f32 #113=(8,128,40,40)f32
torch.cat                torch.cat_9              2 1 113 98 114 dim=1 #113=(8,128,40,40)f32 #98=(8,128,40,40)f32 #114=(8,256,40,40)f32
nn.Conv2d                model.20.cv1.conv        1 1 114 115 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,256,1,1)f32 #114=(8,256,40,40)f32 #115=(8,128,40,40)f32
nn.SiLU                  model.20.cv1.act         1 1 115 116 #115=(8,128,40,40)f32 #116=(8,128,40,40)f32
nn.Conv2d                model.20.m.0.cv1.conv    1 1 116 117 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,1,1)f32 #116=(8,128,40,40)f32 #117=(8,128,40,40)f32
nn.SiLU                  model.20.m.0.cv1.act     1 1 117 118 #117=(8,128,40,40)f32 #118=(8,128,40,40)f32
nn.Conv2d                model.20.m.0.cv2.conv    1 1 118 119 bias=True dilation=(1,1) groups=1 in_channels=128 kernel_size=(3,3) out_channels=128 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,128,3,3)f32 #118=(8,128,40,40)f32 #119=(8,128,40,40)f32
nn.SiLU                  model.20.m.0.cv2.act     1 1 119 120 #119=(8,128,40,40)f32 #120=(8,128,40,40)f32
nn.Conv2d                model.20.cv2.conv        1 1 114 121 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=128 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(128)f32 @weight=(128,256,1,1)f32 #114=(8,256,40,40)f32 #121=(8,128,40,40)f32
nn.SiLU                  model.20.cv2.act         1 1 121 122 #121=(8,128,40,40)f32 #122=(8,128,40,40)f32
torch.cat                torch.cat_10             2 1 120 122 123 dim=1 #120=(8,128,40,40)f32 #122=(8,128,40,40)f32 #123=(8,256,40,40)f32
nn.Conv2d                model.20.cv3.conv        1 1 123 124 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,1,1)f32 #123=(8,256,40,40)f32 #124=(8,256,40,40)f32
nn.SiLU                  model.20.cv3.act         1 1 124 125 #124=(8,256,40,40)f32 #125=(8,256,40,40)f32
nn.Conv2d                model.21.conv            1 1 125 126 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(3,3) out_channels=256 padding=(1,1) padding_mode=zeros stride=(2,2) @bias=(256)f32 @weight=(256,256,3,3)f32 #125=(8,256,40,40)f32 #126=(8,256,20,20)f32
nn.SiLU                  model.21.act             1 1 126 127 #126=(8,256,20,20)f32 #127=(8,256,20,20)f32
torch.cat                torch.cat_11             2 1 127 83 128 dim=1 #127=(8,256,20,20)f32 #83=(8,256,20,20)f32 #128=(8,512,20,20)f32
nn.Conv2d                model.23.cv1.conv        1 1 128 129 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #128=(8,512,20,20)f32 #129=(8,256,20,20)f32
nn.SiLU                  model.23.cv1.act         1 1 129 130 #129=(8,256,20,20)f32 #130=(8,256,20,20)f32
nn.Conv2d                model.23.m.0.cv1.conv    1 1 130 131 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,1,1)f32 #130=(8,256,20,20)f32 #131=(8,256,20,20)f32
nn.SiLU                  model.23.m.0.cv1.act     1 1 131 132 #131=(8,256,20,20)f32 #132=(8,256,20,20)f32
nn.Conv2d                model.23.m.0.cv2.conv    1 1 132 133 bias=True dilation=(1,1) groups=1 in_channels=256 kernel_size=(3,3) out_channels=256 padding=(1,1) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,256,3,3)f32 #132=(8,256,20,20)f32 #133=(8,256,20,20)f32
nn.SiLU                  model.23.m.0.cv2.act     1 1 133 134 #133=(8,256,20,20)f32 #134=(8,256,20,20)f32
nn.Conv2d                model.23.cv2.conv        1 1 128 135 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=256 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(256)f32 @weight=(256,512,1,1)f32 #128=(8,512,20,20)f32 #135=(8,256,20,20)f32
nn.SiLU                  model.23.cv2.act         1 1 135 136 #135=(8,256,20,20)f32 #136=(8,256,20,20)f32
torch.cat                torch.cat_12             2 1 134 136 137 dim=1 #134=(8,256,20,20)f32 #136=(8,256,20,20)f32 #137=(8,512,20,20)f32
nn.Conv2d                model.23.cv3.conv        1 1 137 138 bias=True dilation=(1,1) groups=1 in_channels=512 kernel_size=(1,1) out_channels=512 padding=(0,0) padding_mode=zeros stride=(1,1) @bias=(512)f32 @weight=(512,512,1,1)f32 #137=(8,512,20,20)f32 #138=(8,512,20,20)f32
nn.SiLU                  model.23.cv3.act         1 1 138 139 #138=(8,512,20,20)f32 #139=(8,512,20,20)f32
models.yolo.Detect       24                       3 1 111 125 139 140 @m.0.bias=(255)f32 @m.0.weight=(255,128,1,1)f32 @m.1.bias=(255)f32 @m.1.weight=(255,256,1,1)f32 @m.2.bias=(255)f32 @m.2.weight=(255,512,1,1)f32 @pnnx_0=(1,3,20,20,2)f32 @pnnx_1=(1,3,20,20,2)f32 @pnnx_2=(1,3,40,40,2)f32 @pnnx_3=(1,3,40,40,2)f32 @pnnx_4=(1,3,80,80,2)f32 @pnnx_5=(3)f32 @pnnx_6=(1,3,80,80,2)f32 #111=(8,128,80,80)f32 #125=(8,256,40,40)f32 #139=(8,512,20,20)f32 #140=(8,25200,85)f32
pnnx.Output              pnnx_output_0            1 0 140
"""

    def test_parse_yolov5_full_model(self):
        """Test parsing complete YOLOv5s model with 142 operators"""
        import tempfile
        import os

        # Create temporary param file
        with tempfile.NamedTemporaryFile(mode='w',
                                         suffix='.pnnx.param',
                                         delete=False) as f:
            f.write(self.yolov5_param_content)
            temp_param_path = f.name

        try:
            # Parse the param file
            self.parser.parse_param(temp_param_path)

            # Verify operator and operand counts
            assert self.parser.operator_count == 142
            assert self.parser.operand_count == 141
            assert len(self.parser.operators) == 142

            # Verify first operator (Input)
            first_op = self.parser.operators[0]
            assert first_op.type == 'pnnx.Input'
            assert first_op.name == 'pnnx_input_0'
            assert first_op.input_count == 0
            assert first_op.output_count == 1
            assert '0' in first_op.shape_params
            assert first_op.shape_params['0'] == ([8, 3, 640, 640], 'f32')

            # Verify second operator (Conv2d)
            second_op = self.parser.operators[1]
            assert second_op.type == 'nn.Conv2d'
            assert second_op.name == 'model.0.conv'
            assert second_op.params['bias'] is True
            assert second_op.params['in_channels'] == 3
            assert second_op.params['out_channels'] == 32
            assert second_op.params['kernel_size'] == (6, 6)
            assert second_op.params['stride'] == (2, 2)
            assert 'weight' in second_op.weights
            assert second_op.weights['weight'] == ([32, 3, 6, 6], 'f32')
            assert 'bias' in second_op.weights
            assert second_op.weights['bias'] == ([32], 'f32')

            # Verify SiLU activation
            third_op = self.parser.operators[2]
            assert third_op.type == 'nn.SiLU'
            assert third_op.name == 'model.0.act'

            # Verify pnnx.Expression operator
            expr_op = self.parser.get_operator('pnnx_expr_24')
            assert expr_op is not None
            assert expr_op.type == 'pnnx.Expression'
            assert expr_op.input_count == 2
            assert expr_op.output_count == 1
            assert 'expr' in expr_op.params
            assert expr_op.params['expr'] == 'add(@0,@1)'

            # Verify torch.cat operator
            cat_op = self.parser.get_operator('torch.cat_0')
            assert cat_op is not None
            assert cat_op.type == 'torch.cat'
            assert cat_op.params['dim'] == 1
            assert cat_op.input_count == 2
            assert cat_op.output_count == 1

            # Verify MaxPool2d operator
            maxpool_op = self.parser.get_operator('model.9.m')
            assert maxpool_op is not None
            assert maxpool_op.type == 'nn.MaxPool2d'
            assert maxpool_op.params['kernel_size'] == (5, 5)
            assert maxpool_op.params['stride'] == (1, 1)
            assert maxpool_op.params['padding'] == (2, 2)
            assert maxpool_op.params['ceil_mode'] is False

            # Verify Upsample operator
            upsample_op = self.parser.get_operator('model.11')
            assert upsample_op is not None
            assert upsample_op.type == 'nn.Upsample'
            assert upsample_op.params['mode'] == 'nearest'
            assert upsample_op.params['scale_factor'] == (2.0, 2.0)

            # Verify last operator (YOLO Detect layer)
            last_op = self.parser.operators[-2]  # -2 because last is Output
            assert last_op.type == 'models.yolo.Detect'
            assert last_op.name == '24'
            assert last_op.input_count == 3
            assert last_op.output_count == 1
            # Check multiple weights
            assert 'm.0.weight' in last_op.weights
            assert 'm.0.bias' in last_op.weights
            assert 'm.1.weight' in last_op.weights
            assert 'm.2.weight' in last_op.weights
            # Check anchors
            assert 'pnnx_0' in last_op.weights
            assert last_op.weights['pnnx_0'] == ([1, 3, 20, 20, 2], 'f32')

            # Verify output operator
            output_op = self.parser.operators[-1]
            assert output_op.type == 'pnnx.Output'
            assert output_op.name == 'pnnx_output_0'
            assert output_op.input_count == 1
            assert output_op.output_count == 0

        finally:
            # Cleanup
            os.unlink(temp_param_path)

    def test_yolov5_operator_types(self):
        """Test that all expected operator types are present in YOLOv5"""
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(mode='w',
                                         suffix='.pnnx.param',
                                         delete=False) as f:
            f.write(self.yolov5_param_content)
            temp_param_path = f.name

        try:
            self.parser.parse_param(temp_param_path)

            # Collect all operator types
            op_types = set(op.type for op in self.parser.operators)

            # Verify expected operator types exist
            expected_types = {
                'pnnx.Input', 'pnnx.Output', 'nn.Conv2d', 'nn.SiLU',
                'nn.MaxPool2d', 'nn.Upsample', 'torch.cat', 'pnnx.Expression',
                'models.yolo.Detect'
            }

            assert expected_types.issubset(
                op_types), f"Missing types: {expected_types - op_types}"

            # Count specific operators
            conv2d_count = sum(1 for op in self.parser.operators
                               if op.type == 'nn.Conv2d')
            silu_count = sum(1 for op in self.parser.operators
                             if op.type == 'nn.SiLU')
            cat_count = sum(1 for op in self.parser.operators
                            if op.type == 'torch.cat')

            assert conv2d_count > 0, "Should have Conv2d layers"
            assert silu_count > 0, "Should have SiLU activations"
            assert cat_count > 0, "Should have concatenation operations"

        finally:
            os.unlink(temp_param_path)

    def test_yolov5_operand_graph(self):
        """Test operand graph construction for YOLOv5"""
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(mode='w',
                                         suffix='.pnnx.param',
                                         delete=False) as f:
            f.write(self.yolov5_param_content)
            temp_param_path = f.name

        try:
            self.parser.parse_param(temp_param_path)

            # Check operand count
            assert len(self.parser.operands) == 141

            # Verify first operand
            assert '0' in self.parser.operands
            assert self.parser.operands['0'].producer == 'pnnx_input_0'
            assert 'model.0.conv' in self.parser.operands['0'].consumers

            # Verify an intermediate operand with multiple connections
            if '14' in self.parser.operands:
                operand_14 = self.parser.operands['14']
                assert operand_14.producer is not None
                assert len(operand_14.consumers) > 0

        finally:
            os.unlink(temp_param_path)
