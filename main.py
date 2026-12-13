import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
print(f"Using device: {device_name}")

x = torch.arange(4.0)
x.requires_grad_(True)
print(f'There is grad')
y = 2*torch.dot(x, x)

print(f'Values of x before backward propagation - {x}')
print(f'Values of y before backward propation - {y}')
y.backward(retain_graph=True)

print(f'Values of x.grad after first backward propagation - {x.grad}')
print(f'Values of y.grad after first backward propagation - {y.grad}')

y.backward(retain_graph=True)

print(f'Values of x.grad after second backward propagation - {x.grad}')
print(f'Values of y.grad after second backward propagation - {y.grad}')

