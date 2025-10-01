#!/usr/bin/env python3
"""
Update the web app to use a different trained model.
Usage: python update_web_model.py <checkpoint_path> <num_blocks> <num_channels>
"""

import sys

if len(sys.argv) != 4:
    print("Usage: python update_web_model.py <checkpoint_path> <num_blocks> <num_channels>")
    print("\nExample:")
    print("  python update_web_model.py checkpoints/checkpoint_iter_20.pt 8 128")
    sys.exit(1)

checkpoint_path = sys.argv[1]
num_blocks = sys.argv[2]
num_channels = sys.argv[3]

# Read the current app.py
with open('app.py', 'r') as f:
    content = f.read()

# Update the model path
content = content.replace(
    "MODEL_PATH = 'checkpoints/checkpoint_iter_5.pt'",
    f"MODEL_PATH = '{checkpoint_path}'"
)

# Update the architecture
old_arch = "network = AlphaZeroNet(num_residual_blocks=3, num_channels=32)"
new_arch = f"network = AlphaZeroNet(num_residual_blocks={num_blocks}, num_channels={num_channels})"
content = content.replace(old_arch, new_arch)

# Write back
with open('app.py', 'w') as f:
    f.write(content)

print(f"✓ Updated web app to use:")
print(f"  Model: {checkpoint_path}")
print(f"  Architecture: {num_blocks} blocks, {num_channels} channels")
print(f"\nRestart the web server to see the changes:")
print(f"  pkill -f 'python app.py' && python app.py")

