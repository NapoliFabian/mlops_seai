import torch
import torch.nn as nn


class MultiOutputMLP(nn.Module):
    """
    Multi-output MLP for hierarchical news classification.

    Shared hidden layers:
        - Linear
        - ReLU
        - Dropout

    Classification heads:
        - category_level_1
        - category_level_2
    """

    def __init__(
        self,
        input_dim: int,
        num_classes_level1: int,
        num_classes_level2: int,
        hidden_dims: tuple = (512, 256),
        dropout: float = 0.3,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")

        if num_classes_level1 < 2 or num_classes_level2 < 2:
            raise ValueError("Each output must have at least 2 classes.")

        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")

        self.input_dim = input_dim

        # ----------------------------------------------------
        # Shared hidden layers
        # ----------------------------------------------------

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.extend([
                nn.Linear(previous_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])

            previous_dim = hidden_dim

        self.shared_layers = nn.Sequential(*layers)

        # ----------------------------------------------------
        # Classification heads
        # ----------------------------------------------------

        self.category_level_1_head = nn.Linear(
            previous_dim,
            num_classes_level1,
        )

        self.category_level_2_head = nn.Linear(
            previous_dim,
            num_classes_level2,
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x: torch.Tensor):

        if x.ndim != 2:
            raise ValueError(
                f"Expected a 2D input tensor, received shape {x.shape}."
            )

        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input features, "
                f"received {x.shape[1]}."
            )

        # Convert sparse batches to dense tensors when necessary
        if x.layout != torch.strided:
            x = x.to_dense()

        x = x.float()

        # Shared representation
        features = self.shared_layers(x)

        # Independent predictions
        logits_level1 = self.category_level_1_head(features)
        logits_level2 = self.category_level_2_head(features)

        return logits_level1, logits_level2