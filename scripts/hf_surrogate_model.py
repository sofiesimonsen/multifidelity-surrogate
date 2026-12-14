
"""Multi-grid HF surrogate using the unchanged pretrained LF model."""

import torch
from torch import nn
import torch.nn.functional as F

from surrogate_model import LFSurrogate


class HFSurrogate(nn.Module):

    def __init__(self, n_timesteps=100):
        super().__init__()

        # Pretrained LF surrogate
        self.lf_model = LFSurrogate(
            n_timesteps=n_timesteps
        )

        # HF refinement network
        self.refinement = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv3d(16, 2, kernel_size=1),
        )

        # Initially predict zero correction
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)

    def prepare_lf_input(self, geology):
        """
        Resize geology to the input size expected by
        the pretrained LF model.

        Original HF geology is preserved for refinement.
        """

        if geology.ndim != 5 or geology.shape[1] != 2:
            raise ValueError(
                f"Expected (B,2,D,H,W), got "
                f"{tuple(geology.shape)}"
            )

        target_size = (15, 60, 60)

        if geology.shape[-3:] == target_size:
            return geology

        return F.interpolate(
            geology,
            size=target_size,
            mode="trilinear",
            align_corners=False,
        )

    def predict_step(self, geology, coarse):
        """
        Upsample LF prediction to the original HF grid
        and add the learned HF correction.
        """

        upsampled = F.interpolate(
            coarse,
            size=geology.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )

        refinement_input = torch.cat(
            [geology, upsampled],
            dim=1,
        )

        correction = self.refinement(
            refinement_input
        )

        return upsampled + correction

    def forward(self, geology):

        # LF prediction on LF20 grid
        lf_input = self.prepare_lf_input(geology)

        lf_p, lf_s = self.lf_model(lf_input)

        pressure = []
        swat = []

        for t in range(lf_p.shape[1]):

            coarse = torch.stack(
                [lf_p[:, t], lf_s[:, t]],
                dim=1,
            )

            prediction = self.predict_step(
                geology,
                coarse,
            )

            pressure.append(prediction[:, 0])
            swat.append(prediction[:, 1])

        return (
            torch.stack(pressure, dim=1),
            torch.stack(swat, dim=1),
        )
