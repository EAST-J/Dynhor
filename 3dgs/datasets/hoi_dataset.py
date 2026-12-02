"""Read HO3D v3 training frames with pinhole cameras."""

import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class HOIDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        sequence: str,
        downscale: int = 2,
        *,
        start_idx: int | None = None,
        end_idx: int | None = None,
        step: int = 1,
        integer_pixel_centers: bool = False,
    ):
        data_root = Path(data_root)
        if downscale < 1:
            raise ValueError("downscale must be at least 1")
        if step < 1:
            raise ValueError("step must be at least 1")
        self.sequence = sequence
        self.downscale = downscale
        self.integer_pixel_centers = integer_pixel_centers
        self.sequence_dir = data_root / "train" / sequence
        if not self.sequence_dir.is_dir():
            raise FileNotFoundError(self.sequence_dir)

        valid_ids = {
            line.split("/")[1]
            for line in (data_root / "train.txt").read_text().splitlines()
            if line.startswith(f"{sequence}/")
        }
        self.rgb_paths = {
            path.stem: path
            for path in sorted((self.sequence_dir / "rgb").iterdir())
            if path.suffix.lower() in {".jpg", ".png"}
        }
        # As in NeuS, slice the RGB sequence before filtering annotations.
        self.frame_ids = [
            frame_id
            for frame_id in list(self.rgb_paths)[start_idx:end_idx:step]
            if frame_id in valid_ids
            and (self.sequence_dir / "sam_seg" / f"{frame_id}.png").is_file()
            and (self.sequence_dir / "meta" / f"{frame_id}.pkl").is_file()
        ]
        if not self.frame_ids:
            raise ValueError(
                f"No annotated RGB frames with SAM masks in {self.sequence_dir} "
                f"for slice [{start_idx}:{end_idx}:{step}]"
            )

        corners = torch.as_tensor(
            self._metadata(self.frame_ids[0])["objCorners3DRest"], dtype=torch.float32
        )
        self.bounds = torch.stack((corners.amin(dim=0), corners.amax(dim=0)))

    def _metadata(self, frame_id):
        with (self.sequence_dir / "meta" / f"{frame_id}.pkl").open("rb") as stream:
            return pickle.load(stream, encoding="latin1")

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, index):
        frame_id = self.frame_ids[index]
        meta = self._metadata(frame_id)
        rotation, _ = cv2.Rodrigues(meta["objRot"])
        T_co = np.eye(4, dtype=np.float32)
        T_co[:3, :3] = rotation
        T_co[:3, 3] = np.asarray(meta["objTrans"]).reshape(3)
        T_co[1:3, :] *= -1  # OpenGL to OpenCV camera axes.

        with Image.open(self.rgb_paths[frame_id]) as image:
            width, height = image.size
            size = (max(1, width // self.downscale), max(1, height // self.downscale))
            rgb = np.array(
                image.convert("RGB").resize(size, Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
        with Image.open(self.sequence_dir / "sam_seg" / f"{frame_id}.png") as image:
            labels = np.array(image.convert("RGB").resize(size, Image.Resampling.NEAREST))
        K = np.array(meta["camMat"], dtype=np.float32)
        scale_x, scale_y = size[0] / width, size[1] / height
        K[0] *= scale_x
        K[1] *= scale_y
        if self.integer_pixel_centers:
            # PIL resizes about pixel centers. Keep legacy GSplat intrinsics on its existing path.
            K[0, 2] += (scale_x - 1) / 2
            K[1, 2] += (scale_y - 1) / 2

        return {
            "frame_id": frame_id,
            "rgb": torch.from_numpy(rgb),
            "K": torch.from_numpy(K),
            "T_co": torch.from_numpy(T_co),
            "visible_mask": torch.from_numpy((labels == (0, 255, 0)).all(axis=-1)),
            "background_mask": torch.from_numpy((labels == 0).all(axis=-1)),
        }
