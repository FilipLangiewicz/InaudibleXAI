"""CNN14 of PANNs (Kong et al. 2020), only the inference part.

The layer names agree with the reference code (github.com/qiuqiangkong/audioset_tagging_cnn, MIT licence),
because the names are the keys of the checkpoint. The checkpoint also has the weights of the STFT and of the
mel filters. Thus this file does not need torchlibrosa.
"""

import torch
from torch import nn
from torch.nn import functional as F

WINDOW, HOP, MEL_BINS, CLASSES = 1024, 320, 64, 527


class ConvBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(n_in, n_out, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(n_out, n_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(n_out)
        self.bn2 = nn.BatchNorm2d(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class CNN14(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        lines = WINDOW // 2 + 1
        stft = {part: nn.Conv1d(1, lines, WINDOW, stride=HOP, bias=False) for part in ("conv_real", "conv_imag")}
        self.spectrogram_extractor = nn.ModuleDict({"stft": nn.ModuleDict(stft)})
        self.logmel_extractor = nn.ParameterDict({"melW": nn.Parameter(torch.zeros(lines, MEL_BINS))})
        self.bn0 = nn.BatchNorm2d(MEL_BINS)
        channels = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(channels[i], channels[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, CLASSES)

    def log_mel(self, waves: torch.Tensor) -> torch.Tensor:
        """(clips, samples) -> (clips, 1, frames, mel bands)"""
        x = F.pad(waves[:, None], (WINDOW // 2, WINDOW // 2), mode="reflect")
        stft = self.spectrogram_extractor["stft"]
        power = stft["conv_real"](x) ** 2 + stft["conv_imag"](x) ** 2
        mel = power.transpose(1, 2) @ self.logmel_extractor["melW"]
        return 10 * torch.log10(mel.clamp(min=1e-10))[:, None]

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Log-mel spectrogram -> logits. The reference code returns the sigmoid of these logits."""
        x = self.bn0(log_mel.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 7):
            x = getattr(self, f"conv_block{i}")(x)
            if i < 6:
                x = F.avg_pool2d(x, 2)
        x = x.mean(dim=3)
        x = x.amax(dim=2) + x.mean(dim=2)
        return self.fc_audioset(F.relu(self.fc1(x)))
