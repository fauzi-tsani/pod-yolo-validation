#!/usr/bin/env python3
"""
Memory Monitor for Training

Monitors Python process memory during training and warns if it exceeds threshold.

Usage:
    python scripts/monitor_memory.py --pid <process_id> --max-gb 14
"""

import argparse
import time
import sys
import subprocess
import os


def get_process_memory(pid):
    """Get memory usage of a process in MB."""
    try:
        result = subprocess.run(
            ['ps', '-o', 'rss=', '-p', str(pid)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return int(result.stdout.strip()) / 1024  # Convert KB to MB
    except:
        pass
    return None


def monitor_memory(pid, max_gb, interval=30):
    """Monitor memory usage and warn if exceeding threshold."""
    max_mb = max_gb * 1024
    
    print(f"Monitoring PID {pid} (max: {max_gb}GB)")
    print(f"Checking every {interval} seconds...")
    print("=" * 60)
    
    readings = []
    warnings = 0
    
    try:
        while True:
            mem_mb = get_process_memory(pid)
            
            if mem_mb is None:
                print(f"Process {pid} not found or exited")
                break
            
            mem_gb = mem_mb / 1024
            readings.append(mem_mb)
            
            # Status
            status = "✓"
            if mem_mb > max_mb * 0.9:
                status = "🔴 CRITICAL"
                warnings += 1
            elif mem_mb > max_mb * 0.7:
                status = "⚠️  WARNING"
                warnings += 1
            
            # Trend
            trend = ""
            if len(readings) > 1:
                diff = readings[-1] - readings[-2]
                if diff > 100:  # Increased by >100MB
                    trend = f" ↑ +{diff:.0f}MB"
                elif diff < -100:
                    trend = f" ↓ {diff:.0f}MB"
            
            print(f"{time.strftime('%H:%M:%S')} | {mem_gb:.2f}GB | {status}{trend}")
            
            if warnings >= 5:
                print("\n⚠️  Multiple high memory warnings!")
                print("Consider stopping training and using memory-safe config:")
                print("  ./scripts/train.sh train --platform m4_safe")
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped")
        
        if readings:
            print(f"\nSummary:")
            print(f"  Max memory: {max(readings)/1024:.2f}GB")
            print(f"  Min memory: {min(readings)/1024:.2f}GB")
            print(f"  Avg memory: {sum(readings)/len(readings)/1024:.2f}GB")


def main():
    parser = argparse.ArgumentParser(description='Monitor training memory usage')
    parser.add_argument('--pid', type=int, required=True,
                        help='Process ID to monitor')
    parser.add_argument('--max-gb', type=float, default=14.0,
                        help='Maximum memory threshold in GB (default: 14)')
    parser.add_argument('--interval', type=int, default=30,
                        help='Check interval in seconds (default: 30)')
    
    args = parser.parse_args()
    
    monitor_memory(args.pid, args.max_gb, args.interval)


if __name__ == '__main__':
    main()
