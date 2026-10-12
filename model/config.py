from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256    # longueur max du contexte
    n_layer: int = 4         # nombre de blocs Transformer
    n_head: int = 4          # nombre de têtes d'attention
    n_embd: int = 256        # taille des vecteurs
    dropout: float = 0.1
    use_moe: bool = False
    n_expert: int = 8
    top_k: int = 2
    expert_hidden: int = 512
    aux_weight: float = 0.01