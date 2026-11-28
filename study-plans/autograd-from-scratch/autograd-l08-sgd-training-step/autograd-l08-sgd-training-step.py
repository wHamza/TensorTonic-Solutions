import torch

def sgd_training_step(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, learning_rate: float) -> tuple:
    pi = torch.tanh(inputs@weights + bias)
    L_before = torch.sum((pi - targets) ** 2)
    L_ai = 2*(pi - targets)
    pi_new = 1 - (pi ** 2)
    
    dL_da = L_ai * pi_new
    
    db = torch.sum(dL_da)
    dw = dL_da @ inputs

    



    with torch.no_grad():
        Nweights = weights - (learning_rate * dw)
        Nbias = bias - (learning_rate * db)
    L_after = torch.sum(((torch.tanh(inputs @ Nweights + Nbias)) -
                         targets) ** 2)

    return(L_before, L_after, Nweights, Nbias, dw, db)
            