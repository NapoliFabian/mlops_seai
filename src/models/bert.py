"""
Shared BERT encoder with two classification heads for MN-DS.

Targets:
    - category_level_1
    - category_level_2
"""

from pathlib import Path
import json

import torch
import torch.nn as nn
from transformers import AutoModel


class BertMultiOutputClassifier(nn.Module):
    """BERT encoder shared by two independent multiclass classifiers."""

    def __init__(
        self,
        model_name: str = "google-bert/bert-base-uncased",
        num_classes_level1: int = 17,
        num_classes_level2: int = 109,
        dropout: float = 0.1,
        encoder: nn.Module | None = None,
    ):
        super().__init__()

        self.bert = (
            encoder
            if encoder is not None
            else AutoModel.from_pretrained(model_name)
        )

        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)

        self.category_level_1_head = nn.Linear(
            hidden_size,
            num_classes_level1,
        )
        self.category_level_2_head = nn.Linear(
            hidden_size,
            num_classes_level2,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ):
        encoder_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if token_type_ids is not None:
            encoder_inputs["token_type_ids"] = token_type_ids

        outputs = self.bert(**encoder_inputs)

        # BERT's [CLS] representation is used as the document representation.
        pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)

        logits_level1 = self.category_level_1_head(pooled)
        logits_level2 = self.category_level_2_head(pooled)

        return logits_level1, logits_level2


def save_bert_artifacts(
    model: BertMultiOutputClassifier,
    tokenizer,
    output_dir: str | Path,
    model_config: dict,
) -> None:
    """
    Save the fine-tuned encoder, tokenizer, classification heads and metadata.

    Directory structure:
        output_dir/
            encoder/          Hugging Face BERT encoder
            tokenizer/        Hugging Face tokenizer
            classification_heads.pt
            model_config.json
    """
    output_dir = Path(output_dir)
    encoder_dir = output_dir / "encoder"
    tokenizer_dir = output_dir / "tokenizer"

    output_dir.mkdir(parents=True, exist_ok=True)

    model.bert.save_pretrained(
        encoder_dir,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(tokenizer_dir)

    torch.save(
        {
            "category_level_1_head": model.category_level_1_head.state_dict(),
            "category_level_2_head": model.category_level_2_head.state_dict(),
        },
        output_dir / "classification_heads.pt",
    )

    with (output_dir / "model_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            model_config,
            file,
            ensure_ascii=False,
            indent=4,
        )


def load_bert_classifier(
    model_dir: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[BertMultiOutputClassifier, object, dict]:
    """Load a model previously saved by save_bert_artifacts."""
    model_dir = Path(model_dir)

    config_path = model_dir / "model_config.json"
    heads_path = model_dir / "classification_heads.pt"
    encoder_dir = model_dir / "encoder"
    tokenizer_dir = model_dir / "tokenizer"

    for path in (config_path, heads_path, encoder_dir, tokenizer_dir):
        if not path.exists():
            raise FileNotFoundError(f"Missing BERT artifact: {path}")

    with config_path.open("r", encoding="utf-8") as file:
        model_config = json.load(file)

    encoder = AutoModel.from_pretrained(encoder_dir)

    model = BertMultiOutputClassifier(
        model_name=model_config["model_name"],
        num_classes_level1=model_config["num_classes_level1"],
        num_classes_level2=model_config["num_classes_level2"],
        dropout=model_config["dropout"],
        encoder=encoder,
    )

    try:
        heads = torch.load(
            heads_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        heads = torch.load(heads_path, map_location="cpu")

    model.category_level_1_head.load_state_dict(
        heads["category_level_1_head"]
    )
    model.category_level_2_head.load_state_dict(
        heads["category_level_2_head"]
    )

    model.to(device)
    model.eval()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    return model, tokenizer, model_config
