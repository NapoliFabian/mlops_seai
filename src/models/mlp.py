import torch
import torch.nn as nn


class MultiOutputMLP(nn.Module):
    """
    Multi-output MLP with independent backbones.

    Architecture:

        Input
          |
          |----------------------|
          |                      |
      Level 1 MLP            Level 2 MLP
          |                      |
      Level 1 Head           Level 2 Head
          |                      |
      17 classes             109 classes

    No shared parameters between the two tasks.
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

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")

        if num_classes_level1 < 2 or num_classes_level2 < 2:
            raise ValueError("Each output must have at least 2 classes.")

        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")

        self.input_dim = input_dim

        self.hidden_dims = tuple(hidden_dims)

        # ----------------------------------------------------
        # LEVEL 1 BACKBONE
        # ----------------------------------------------------

        self.level1_backbone = self._build_backbone(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        # ----------------------------------------------------
        # LEVEL 2 BACKBONE
        # ----------------------------------------------------

        self.level2_backbone = self._build_backbone(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        # ----------------------------------------------------
        # CLASSIFICATION HEADS
        # ----------------------------------------------------

        final_dim = hidden_dims[-1]

        self.category_level_1_head = nn.Linear(
            final_dim,
            num_classes_level1,
        )

        self.category_level_2_head = nn.Linear(
            final_dim,
            num_classes_level2,
        )

    # ========================================================
    # BACKBONE BUILDER
    # ========================================================

    @staticmethod
    def _build_backbone(
        input_dim: int,
        hidden_dims: tuple,
        dropout: float,
    ):

        layers = []

        previous_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.extend([
                nn.Linear(
                    previous_dim,
                    hidden_dim,
                ),

                nn.ReLU(),

                nn.Dropout(dropout),
            ])

            previous_dim = hidden_dim

        return nn.Sequential(*layers)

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

        # Convert sparse tensors to dense when necessary.
        if x.layout != torch.strided:
            x = x.to_dense()

        x = x.float()

        # ----------------------------------------------------
        # INDEPENDENT FEATURE EXTRACTION
        # ----------------------------------------------------

        features_level1 = self.level1_backbone(x)

        features_level2 = self.level2_backbone(x)

        # ----------------------------------------------------
        # INDEPENDENT PREDICTIONS
        # ----------------------------------------------------

        logits_level1 = self.category_level_1_head(
            features_level1
        )

        logits_level2 = self.category_level_2_head(
            features_level2
        )

        return logits_level1, logits_level2