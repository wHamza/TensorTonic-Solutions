import torch

def scalar_neuron_module(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    a = bias + torch.dot(weights, inputs)

    if nonlinear:
        return torch.tanh(a)
    else:
        return a
