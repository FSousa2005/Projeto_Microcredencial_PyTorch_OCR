"""Arquiteturas OCR comparadas: CNN+CTC, CNN+BiGRU+CTC, CNN+BiLSTM+CTC e referência V1."""

from __future__ import annotations

import torch
from torch import nn

from .dataset import IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES


class CompactCNNBackbone(nn.Module):
    """Extrator convolucional compacto partilhado pelos 3 modelos.

    Entrada:  [B, 1, 64, 256]
    Saída:    [B, T=64, C=128] (sequência horizontal da esquerda para a direita)
    """

    def __init__(self, out_channels: int = 128):
        super().__init__()
        self.out_channels = out_channels
        self.features = nn.Sequential(
            # [B, 1, 64, 256] -> [B, 32, 32, 128]
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),

            # [B, 32, 32, 128] -> [B, 64, 16, 64]
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),

            # [B, 64, 16, 64] -> [B, 128, 4, 64] (reduz só altura para preservar T=64 horizontal)
            nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(4, 1)),

            # [B, 128, 4, 64] -> [B, 128, 1, 64]
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)      # [B, C, 1, W]
        x = x.squeeze(2)          # [B, C, W]
        x = x.permute(0, 2, 1)    # [B, W, C] -> sequência horizontal [B, T, C]
        return x


class OCRModel(nn.Module):
    """Modelo unificado que partilha exatamente a mesma CNN entre os 3 variantes.

    rnn_type:
      - "none"   -> Modelo 1: CNN + CTC
      - "bigru"  -> Modelo 2: CNN + BiGRU + CTC
      - "bilstm" -> Modelo 3: CNN + BiLSTM + CTC
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        rnn_type: str = "none",
        cnn_channels: int = 128,
        rnn_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        rnn_type = rnn_type.lower()
        if rnn_type not in ("none", "bigru", "bilstm"):
            raise ValueError(f"rnn_type inválido: {rnn_type!r}. Usa 'none', 'bigru' ou 'bilstm'.")

        self.rnn_type = rnn_type
        self.backbone = CompactCNNBackbone(out_channels=cnn_channels)
        self.dropout = nn.Dropout(dropout)

        if rnn_type == "none":
            self.rnn = None
            head_in = cnn_channels
        elif rnn_type == "bigru":
            self.rnn = nn.GRU(
                input_size=cnn_channels,
                hidden_size=rnn_hidden,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
            head_in = rnn_hidden * 2
        else:
            self.rnn = nn.LSTM(
                input_size=cnn_channels,
                hidden_size=rnn_hidden,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
            head_in = rnn_hidden * 2

        self.classifier = nn.Linear(head_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.backbone(x)  # [B, T, C]
        if self.rnn is not None:
            seq, _ = self.rnn(seq)
        seq = self.dropout(seq)
        return self.classifier(seq)  # [B, T, num_classes]


class RedeNeuronalV1(nn.Module):
    """Arquitetura original da V1 (mantida intacta apenas para referência com modelo78.pt)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        with torch.no_grad():
            dummy = torch.randn(1, 1, IMG_HEIGHT, IMG_WIDTH)
            _, c, _, w = self.conv_layer(dummy).shape
            input_size = w * c

        self.rnn1 = nn.GRU(input_size=input_size, hidden_size=512, num_layers=1, bidirectional=True, batch_first=True)
        self.rnn2 = nn.GRU(input_size=512 * 2, hidden_size=512, num_layers=1, bidirectional=True, batch_first=True)
        self.fully_connected = nn.Linear(512 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layer(x)
        x = x.permute(0, 2, 1, 3)
        x = x.contiguous().view(x.size(0), x.size(1), -1)
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)
        return self.fully_connected(x)


def build_model(model_key: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Fábrica simples para os 3 modelos da experiência."""
    mapping = {
        "cnn_ctc": "none",
        "cnn_bigru_ctc": "bigru",
        "cnn_bilstm_ctc": "bilstm",
    }
    if model_key not in mapping:
        raise ValueError(f"Modelo desconhecido: {model_key!r}. Opções: {list(mapping)}")
    return OCRModel(num_classes=num_classes, rnn_type=mapping[model_key])
