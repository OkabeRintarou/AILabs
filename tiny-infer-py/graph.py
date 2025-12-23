"""
Computational Graph - Build and manage computation graph from PNNX model
"""

from typing import Dict, List, Set, Optional, Any
from dataclasses import dataclass, field
from pnnx_parser import PNNXParser, Operator, Operand
from tensor import Tensor
import numpy as np


@dataclass
class GraphNode:
    """Node in the computational graph representing an operator"""
    operator: Operator
    inputs: List['GraphNode'] = field(default_factory=list)
    outputs: List['GraphNode'] = field(default_factory=list)
    
    def __repr__(self):
        return f"GraphNode({self.operator.name}: {self.operator.type})"
    
    def __hash__(self):
        return hash(self.operator.name)
    
    def __eq__(self, other):
        if not isinstance(other, GraphNode):
            return False
        return self.operator.name == other.operator.name


class ComputationalGraph:
    """
    Computational graph built from PNNX model
    
    Provides topology analysis, execution order, and graph traversal
    """
    
    def __init__(self, parser: PNNXParser):
        """
        Initialize graph from PNNX parser
        
        Args:
            parser: PNNXParser instance with parsed model
        """
        self.parser = parser
        self.nodes: Dict[str, GraphNode] = {}
        self.input_nodes: List[GraphNode] = []
        self.output_nodes: List[GraphNode] = []
        
        self._build_graph()
    
    def _build_graph(self) -> None:
        """Build the computational graph from parsed operators"""
        # Create nodes for all operators
        for op in self.parser.operators:
            node = GraphNode(operator=op)
            self.nodes[op.name] = node
        
        # Build connections based on operands
        for op in self.parser.operators:
            node = self.nodes[op.name]
            
            # Connect inputs
            for input_name in op.inputs:
                if input_name in self.parser.operands:
                    operand = self.parser.operands[input_name]
                    if operand.producer and operand.producer in self.nodes:
                        producer_node = self.nodes[operand.producer]
                        node.inputs.append(producer_node)
                        producer_node.outputs.append(node)
        
        # Identify input and output nodes
        self._identify_io_nodes()
    
    def _identify_io_nodes(self) -> None:
        """Identify input and output nodes of the graph"""
        for node in self.nodes.values():
            # Input nodes: no inputs or only pnnx.Input type
            if not node.inputs or node.operator.type == "pnnx.Input":
                self.input_nodes.append(node)
            
            # Output nodes: no outputs or pnnx.Output type
            if not node.outputs or node.operator.type == "pnnx.Output":
                self.output_nodes.append(node)
    
    def get_node(self, name: str) -> Optional[GraphNode]:
        """Get node by operator name"""
        return self.nodes.get(name)
    
    def get_execution_order(self) -> List[GraphNode]:
        """
        Get topologically sorted execution order using Kahn's algorithm
        
        Returns:
            List of nodes in execution order
        """
        # Calculate in-degree for each node
        in_degree = {name: 0 for name in self.nodes}
        for node in self.nodes.values():
            for output_node in node.outputs:
                in_degree[output_node.operator.name] += 1
        
        # Queue with nodes having no dependencies
        queue = [node for node in self.nodes.values() if in_degree[node.operator.name] == 0]
        execution_order = []
        
        while queue:
            # Process node with no remaining dependencies
            current = queue.pop(0)
            execution_order.append(current)
            
            # Reduce in-degree for all output nodes
            for output_node in current.outputs:
                in_degree[output_node.operator.name] -= 1
                if in_degree[output_node.operator.name] == 0:
                    queue.append(output_node)
        
        # Check for cycles
        if len(execution_order) != len(self.nodes):
            raise ValueError("Graph contains cycles")
        
        return execution_order
    
    def get_forward_path(self, from_node: str, to_node: str) -> Optional[List[GraphNode]]:
        """
        Find path from one node to another using BFS
        
        Args:
            from_node: Starting node name
            to_node: Target node name
            
        Returns:
            Path as list of nodes, or None if no path exists
        """
        if from_node not in self.nodes or to_node not in self.nodes:
            return None
        
        start = self.nodes[from_node]
        target = self.nodes[to_node]
        
        if start == target:
            return [start]
        
        # BFS
        queue = [(start, [start])]
        visited = {start}
        
        while queue:
            current, path = queue.pop(0)
            
            for next_node in current.outputs:
                if next_node == target:
                    return path + [next_node]
                
                if next_node not in visited:
                    visited.add(next_node)
                    queue.append((next_node, path + [next_node]))
        
        return None
    
    def get_subgraph(self, node_names: List[str]) -> 'ComputationalGraph':
        """
        Extract subgraph containing specified nodes
        
        Args:
            node_names: List of operator names to include
            
        Returns:
            New ComputationalGraph with only specified nodes
        """
        # Create new parser with filtered operators
        from pnnx_parser import PNNXParser
        subparser = PNNXParser()
        
        # Copy selected operators
        for name in node_names:
            if name in self.nodes:
                subparser.operators.append(self.nodes[name].operator)
        
        # Copy relevant operands and weights
        subparser.operands = {}
        for op in subparser.operators:
            for input_name in op.inputs + op.outputs:
                if input_name in self.parser.operands:
                    subparser.operands[input_name] = self.parser.operands[input_name]
        
        subparser.weights_data = self.parser.weights_data
        subparser.operator_count = len(subparser.operators)
        subparser.operand_count = len(subparser.operands)
        
        return ComputationalGraph(subparser)
    
    def get_predecessors(self, node_name: str) -> List[GraphNode]:
        """Get all predecessor nodes (inputs)"""
        if node_name not in self.nodes:
            return []
        return self.nodes[node_name].inputs.copy()
    
    def get_successors(self, node_name: str) -> List[GraphNode]:
        """Get all successor nodes (outputs)"""
        if node_name not in self.nodes:
            return []
        return self.nodes[node_name].outputs.copy()
    
    def get_node_depth(self, node_name: str) -> int:
        """
        Get depth of node in graph (distance from input nodes)
        
        Args:
            node_name: Operator name
            
        Returns:
            Depth (0 for input nodes)
        """
        if node_name not in self.nodes:
            return -1
        
        node = self.nodes[node_name]
        
        # Input nodes have depth 0
        if node in self.input_nodes:
            return 0
        
        # BFS to find shortest path from any input node
        queue = [(input_node, 0) for input_node in self.input_nodes]
        visited = set(self.input_nodes)
        
        while queue:
            current, depth = queue.pop(0)
            
            for next_node in current.outputs:
                if next_node == node:
                    return depth + 1
                
                if next_node not in visited:
                    visited.add(next_node)
                    queue.append((next_node, depth + 1))
        
        return -1
    
    def get_layers_by_depth(self) -> Dict[int, List[GraphNode]]:
        """
        Group nodes by their depth in the graph
        
        Returns:
            Dictionary mapping depth to list of nodes at that depth
        """
        layers = {}
        for node in self.nodes.values():
            depth = self.get_node_depth(node.operator.name)
            if depth >= 0:
                if depth not in layers:
                    layers[depth] = []
                layers[depth].append(node)
        return layers
    
    def print_summary(self) -> None:
        """Print graph summary"""
        print(f"\n{'='*60}")
        print(f"Computational Graph Summary")
        print(f"{'='*60}")
        print(f"Total nodes: {len(self.nodes)}")
        print(f"Input nodes: {len(self.input_nodes)}")
        print(f"Output nodes: {len(self.output_nodes)}")
        print(f"\nInput Nodes:")
        for node in self.input_nodes:
            print(f"  - {node.operator.name} ({node.operator.type})")
        print(f"\nOutput Nodes:")
        for node in self.output_nodes:
            print(f"  - {node.operator.name} ({node.operator.type})")
        
        # Print layer statistics
        layers = self.get_layers_by_depth()
        print(f"\nGraph Depth: {max(layers.keys()) if layers else 0}")
        print(f"\nNodes by Layer:")
        for depth in sorted(layers.keys()):
            print(f"  Layer {depth}: {len(layers[depth])} nodes")
        
        # Print operator type statistics
        type_counts = {}
        for node in self.nodes.values():
            op_type = node.operator.type
            type_counts[op_type] = type_counts.get(op_type, 0) + 1
        
        print(f"\nOperator Types:")
        for op_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  - {op_type}: {count}")
        print(f"{'='*60}\n")
    
    def print_execution_order(self) -> None:
        """Print the execution order of nodes"""
        print(f"\n{'='*60}")
        print(f"Execution Order")
        print(f"{'='*60}")
        order = self.get_execution_order()
        for i, node in enumerate(order):
            inputs_str = ', '.join([n.operator.name for n in node.inputs]) if node.inputs else 'None'
            outputs_str = ', '.join([n.operator.name for n in node.outputs]) if node.outputs else 'None'
            print(f"{i+1:3d}. {node.operator.name:20s} ({node.operator.type:20s})")
            print(f"      Inputs:  [{inputs_str}]")
            print(f"      Outputs: [{outputs_str}]")
        print(f"{'='*60}\n")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert graph to dictionary representation"""
        return {
            'nodes': {
                name: {
                    'operator': node.operator.name,
                    'type': node.operator.type,
                    'inputs': [n.operator.name for n in node.inputs],
                    'outputs': [n.operator.name for n in node.outputs],
                    'params': node.operator.params,
                    'depth': self.get_node_depth(name)
                }
                for name, node in self.nodes.items()
            },
            'input_nodes': [n.operator.name for n in self.input_nodes],
            'output_nodes': [n.operator.name for n in self.output_nodes],
            'node_count': len(self.nodes),
            'max_depth': max(self.get_layers_by_depth().keys()) if self.get_layers_by_depth() else 0
        }
    
    def to_dot(self, detailed: bool = False, show_shapes: bool = True) -> str:
        """
        Export graph to DOT format for visualization with Graphviz
        
        Args:
            detailed: If True, show all parameters and weights
            show_shapes: If True, show tensor shapes on edges
            
        Returns:
            DOT format string
            
        Example:
            >>> graph = ComputationalGraph(parser)
            >>> dot_str = graph.to_dot()
            >>> with open('graph.dot', 'w') as f:
            ...     f.write(dot_str)
            >>> # Then run: dot -Tpng graph.dot -o graph.png
        """
        lines = ['digraph ComputationalGraph {']
        lines.append('    rankdir=TB;')
        lines.append('    node [shape=box, style=rounded];')
        lines.append('    edge [fontsize=10];')
        lines.append('')
        
        # Define node styles for different operator types
        styles = {
            'pnnx.Input': 'style=filled, fillcolor=lightgreen',
            'pnnx.Output': 'style=filled, fillcolor=lightcoral',
            'nn.Conv2d': 'style=filled, fillcolor=lightblue',
            'nn.Linear': 'style=filled, fillcolor=lightblue',
            'nn.BatchNorm2d': 'style=filled, fillcolor=lightyellow',
            'nn.ReLU': 'style=filled, fillcolor=lightpink',
            'nn.MaxPool2d': 'style=filled, fillcolor=lightcyan',
            'F.sigmoid': 'style=filled, fillcolor=lightpink',
            'torch.cat': 'style=filled, fillcolor=wheat',
        }
        
        # Add nodes
        for name, node in self.nodes.items():
            op = node.operator
            
            # Build label
            label_parts = [f"{op.name}\\n{op.type}"]
            
            if detailed:
                # Add key parameters
                if op.params:
                    params_str = []
                    for k, v in list(op.params.items())[:3]:  # Show first 3 params
                        if isinstance(v, (int, float, bool, str)):
                            params_str.append(f"{k}={v}")
                    if params_str:
                        label_parts.append("\\n" + "\\n".join(params_str))
                
                # Add weight info
                if op.weights:
                    weight_info = []
                    for w_name, (shape, dtype) in op.weights.items():
                        shape_str = 'x'.join(map(str, shape))
                        weight_info.append(f"{w_name}: {shape_str}")
                    if weight_info:
                        label_parts.append("\\n" + "\\n".join(weight_info))
            
            label = ''.join(label_parts)
            
            # Get style for this operator type
            style = styles.get(op.type, 'style=filled, fillcolor=white')
            
            lines.append(f'    "{name}" [label="{label}", {style}];')
        
        lines.append('')
        
        # Add edges
        for name, node in self.nodes.items():
            for i, output_node in enumerate(node.outputs):
                # Find the operand connecting these nodes
                edge_label = ''
                if show_shapes:
                    # Try to find operand info
                    for operand_name in node.operator.outputs:
                        if operand_name in self.parser.operands:
                            operand = self.parser.operands[operand_name]
                            if operand_name in node.operator.shape_params:
                                shape, dtype = node.operator.shape_params[operand_name]
                                shape_str = 'x'.join(map(str, shape))
                                edge_label = f'[label="{operand_name}\\n{shape_str}\\n{dtype}"]'
                                break
                            elif operand_name in output_node.operator.shape_params:
                                shape, dtype = output_node.operator.shape_params[operand_name]
                                shape_str = 'x'.join(map(str, shape))
                                edge_label = f'[label="{operand_name}\\n{shape_str}\\n{dtype}"]'
                                break
                
                lines.append(f'    "{name}" -> "{output_node.operator.name}" {edge_label};')
        
        lines.append('}')
        return '\n'.join(lines)
    
    def save_dot(self, filepath: str, detailed: bool = False, show_shapes: bool = True) -> None:
        """
        Save graph to DOT file
        
        Args:
            filepath: Output file path
            detailed: If True, show all parameters and weights
            show_shapes: If True, show tensor shapes on edges
            
        Example:
            >>> graph.save_dot('model.dot')
            >>> # Then: dot -Tpng model.dot -o model.png
            >>> # Or: dot -Tsvg model.dot -o model.svg
        """
        dot_str = self.to_dot(detailed=detailed, show_shapes=show_shapes)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(dot_str)
        print(f"DOT file saved to: {filepath}")
        print(f"To generate image, run:")
        print(f"  dot -Tpng {filepath} -o {filepath.replace('.dot', '.png')}")
        print(f"  dot -Tsvg {filepath} -o {filepath.replace('.dot', '.svg')}")
    
    def render_dot(self, filepath: str = 'graph', format: str = 'png', 
                   detailed: bool = False, show_shapes: bool = True, 
                   cleanup: bool = True) -> str:
        """
        Render graph directly to image using graphviz
        
        Args:
            filepath: Output file path (without extension)
            format: Output format ('png', 'svg', 'pdf', etc.)
            detailed: If True, show all parameters and weights
            show_shapes: If True, show tensor shapes on edges
            cleanup: If True, remove intermediate .dot file
            
        Returns:
            Path to generated file
            
        Example:
            >>> graph.render_dot('model', format='png')
            'model.png'
        """
        try:
            import subprocess
            
            dot_path = f"{filepath}.dot"
            output_path = f"{filepath}.{format}"
            
            # Save DOT file
            self.save_dot(dot_path, detailed=detailed, show_shapes=show_shapes)
            
            # Render with graphviz
            result = subprocess.run(
                ['dot', f'-T{format}', dot_path, '-o', output_path],
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"Graphviz error: {result.stderr}")
            
            print(f"Graph rendered to: {output_path}")
            
            # Cleanup
            if cleanup:
                import os
                os.remove(dot_path)
                print(f"Removed intermediate file: {dot_path}")
            
            return output_path
            
        except FileNotFoundError:
            print("Error: Graphviz not found. Please install graphviz:")
            print("  Ubuntu/Debian: sudo apt-get install graphviz")
            print("  macOS: brew install graphviz")
            print("  Windows: Download from https://graphviz.org/download/")
            raise
