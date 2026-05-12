#!/usr/bin/env python3
"""
Script to convert PyTorch model to C++ header and source files
The model data is embedded as a const uint8_t array
"""

import sys

def model_to_header(model_path, header_path='model_data.h', source_path='model_data.cpp'):
    """
    Convert a PyTorch model file to C++ header and source files.
    
    Args:
        model_path: Path to the PyTorch .pt model file
        header_path: Output header file path
        source_path: Output source file path
    """
    with open(model_path, 'rb') as f:
        model_data = f.read()
    
    data_size = len(model_data)
    
    # Generate header content
    header_content = f"""#pragma once
#include <cstddef>
#include <cstdint>

namespace transnet {{
constexpr size_t model_data_size = {data_size};
extern const uint8_t model_data[model_data_size];
}} // namespace transnet
"""
    
    # Generate source content
    source_lines = ['#include "model_data.h"']
    source_lines.append(f'namespace transnet {{')
    source_lines.append(f'const uint8_t model_data[{data_size}] = {{')
    
    # Format the data in chunks of 16 bytes per line
    line = '    '
    count = 0
    for byte in model_data:
        line += f'0x{byte:02x}, '
        count += 1
        if count == 16:
            source_lines.append(line)
            line = '    '
            count = 0
    
    if count > 0:
        source_lines.append(line)
    
    source_lines.append('};')
    source_lines.append('} // namespace transnet')
    
    source_content = '\n'.join(source_lines)
    
    # Write files
    with open(header_path, 'w') as f:
        f.write(header_content)
    
    with open(source_path, 'w') as f:
        f.write(source_content)
    
    print(f"Header file written to: {header_path}")
    print(f"Source file written to: {source_path}")
    print(f"Model size: {data_size} bytes")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python model_to_header.py <model_path> [output_header] [output_source]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    header_path = sys.argv[2] if len(sys.argv) > 2 else 'model_data.h'
    source_path = sys.argv[3] if len(sys.argv) > 3 else 'model_data.cpp'
    
    model_to_header(model_path, header_path, source_path)