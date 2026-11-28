import torch
import torch.nn.functional as F

def siglip_pairwise_loss(
    image_embeddings: torch.Tensor, text_embeddings: torch.Tensor,
    logit_scale: int | float, bias: int | float,
) -> dict:
    
    B = image_embeddings.shape[0]
    z = 2 * torch.eye(B) - 1


    
    
    image_embeddings = F.normalize(image_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)

    pair_labels = 2 * torch.eye(B, device=image_embeddings.device) - 1
    

    logits = logit_scale * (image_embeddings @ text_embeddings.T) + bias
    
    au = 1 + torch.exp(-z * logits)
    son = -F.logsigmoid(pair_labels * logits)
    loss = son.mean()


    return {"loss": loss, "logits": logits, "pair_labels":pair_labels}

