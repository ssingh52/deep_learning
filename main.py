import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
print(f"Using device: {device_name}")

print('hello')