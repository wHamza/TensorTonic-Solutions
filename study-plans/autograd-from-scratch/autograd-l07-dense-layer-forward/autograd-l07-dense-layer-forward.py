import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:

    a = weight_matrix @ inputs + biases

    if nonlinear:
        return torch.tanh(a)
    return a

