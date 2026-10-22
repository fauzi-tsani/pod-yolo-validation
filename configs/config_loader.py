#!/usr/bin/env python3
"""
Configuration loader with inheritance support.

Usage:
    from config_loader import load_training_config
    config = load_training_config('m4_16gb_memory_safe')
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two configs, with override taking precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def load_training_config(platform: Optional[str] = None, config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load training configuration with platform inheritance.
    
    Priority: config_path > platform > base_config.yaml
    
    Args:
        platform: Platform name (m4_16gb_memory_safe, colab, etc.)
        config_path: Direct path to config file
        
    Returns:
        Merged configuration dictionary
    """
    config_dir = Path(__file__).parent
    base_config = load_yaml(str(config_dir / 'base_config.yaml'))
    
    if config_path and os.path.exists(config_path):
        platform_config = load_yaml(config_path)
        return merge_configs(base_config, platform_config)
    
    if platform:
        platform_path = config_dir / 'platforms' / f'{platform}.yaml'
        if platform_path.exists():
            platform_config = load_yaml(str(platform_path))
            return merge_configs(base_config, platform_config)
    
    return base_config


def get_platform_config_path(platform: str) -> Optional[str]:
    """Get the full path to a platform config file."""
    config_dir = Path(__file__).parent
    platform_path = config_dir / 'platforms' / f'{platform}.yaml'
    return str(platform_path) if platform_path.exists() else None


def validate_config(config: Dict[str, Any]) -> list:
    """Validate configuration and return list of warnings."""
    warnings = []
    
    if config.get('workers', 8) > 0 and config.get('device') == 'mps':
        warnings.append("workers > 0 may cause memory leaks on MPS - set workers: 0 for stability")
    
    if config.get('batch', 16) > 32:
        warnings.append(f"Large batch size ({config['batch']}) may cause OOM on 16GB systems")
    
    if config.get('optimizer') == 'SGD' and config.get('device') == 'mps':
        warnings.append("SGD on MPS can be unstable - consider AdamW for better convergence")
    
    return warnings


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Load and display training configuration')
    parser.add_argument('--platform', type=str, help='Platform name')
    parser.add_argument('--config', type=str, help='Config file path')
    
    args = parser.parse_args()
    config = load_training_config(args.platform, args.config)
    
    print("Configuration loaded:")
    for key, value in sorted(config.items()):
        print(f"  {key}: {value}")
    
    warnings = validate_config(config)
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ⚠ {w}")