"""Read HO3D v3 and ObjTracker training frames with pinhole cameras."""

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
        obj_info_dir: Path | None = None,
        template_mesh: Path | None = None,
        initial_bounds: list[float] | None = None,
        monocular_normal_dir: str = "monocular_normal_moge",
    ):
        data_root = Path(data_root)
        if downscale < 1:
            raise ValueError("downscale must be at least 1")
        if step < 1:
            raise ValueError("step must be at least 1")
        self.sequence = sequence
        self.downscale = downscale
        self.integer_pixel_centers = integer_pixel_centers
        self.obj_info_dir = Path(obj_info_dir) if obj_info_dir is not None else None
        self.length_unit = "ObjTracker normalized units" if obj_info_dir is not None else "meters"
        self.sequence_dir = data_root / sequence if obj_info_dir is not None else data_root / "train" / sequence
        self.normal_dir = self.sequence_dir / monocular_normal_dir
        if not self.sequence_dir.is_dir():
            raise FileNotFoundError(self.sequence_dir)

        if obj_info_dir is None:
            valid_ids = {
                line.split("/")[1]
                for line in (data_root / "train.txt").read_text().splitlines()
                if line.startswith(f"{sequence}/")
            }
        else:
            valid_ids = {path.stem for path in self.obj_info_dir.glob("*.npz")}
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
            and (self.obj_info_dir is not None or (self.sequence_dir / "meta" / f"{frame_id}.pkl").is_file())
        ]
        if not self.frame_ids:
            raise ValueError(
                f"No annotated RGB frames with SAM masks in {self.sequence_dir} "
                f"for slice [{start_idx}:{end_idx}:{step}]"
            )

        if initial_bounds is not None:
            bounds = torch.as_tensor(initial_bounds, dtype=torch.float32).reshape(2, 3)
            if not bounds.isfinite().all() or not (bounds[0] < bounds[1]).all():
                raise ValueError("Initial bounds require finite minima below the corresponding maxima")
            self.bounds = bounds
            return
        if obj_info_dir is None:
            vertices = self._metadata(self.frame_ids[0])["objCorners3DRest"]
        else:
            if template_mesh is None:
                raise ValueError("ObjTracker data requires its pose template OBJ or explicit initial bounds")
            # Read the raw OBJ vertices so UV seams do not duplicate them before centering.
            with Path(template_mesh).open() as stream:
                vertices = np.asarray(
                    [line.split()[1:4] for line in stream if line.split(maxsplit=1)[:1] == ["v"]],
                    dtype=np.float32,
                )
            # ObjTracker normalizes the prior to a radius of one half before estimating poses.
            vertices -= vertices.mean(axis=0)
            vertices /= 2 * np.linalg.norm(vertices, axis=1).max()
        vertices = torch.as_tensor(vertices, dtype=torch.float32)
        self.bounds = torch.stack((vertices.amin(dim=0), vertices.amax(dim=0)))

    def _metadata(self, frame_id):
        with (self.sequence_dir / "meta" / f"{frame_id}.pkl").open("rb") as stream:
            return pickle.load(stream, encoding="latin1")

    def __len__(self):
        return len(self.frame_ids)

    def monocular_normal_path(self, frame_id):
        return self.normal_dir / f"{frame_id}.png"

    def load_monocular_normal(self, frame_id, size):
        with Image.open(self.monocular_normal_path(frame_id)) as image:
            rgb = np.array(
                image.convert("RGB").resize(size, Image.Resampling.NEAREST),
                dtype=np.float32,
            )
        # These MoGe exports store camera-facing OpenCV XYZ as RGB in [0, 255].
        return torch.from_numpy(rgb / 127.5 - 1)

    def _camera(self, frame_id):
        T_co = np.eye(4, dtype=np.float32)
        if self.obj_info_dir is not None:
            # ObjTracker saves column-vector object-to-OpenCV-camera extrinsics.
            with np.load(self.obj_info_dir / f"{frame_id}.npz") as pose:
                T_co[:3, :3] = pose["R"]
                T_co[:3, 3] = pose["T"].reshape(3)
                K = np.asarray(pose["K"], dtype=np.float32)
            return K, T_co
        meta = self._metadata(frame_id)
        rotation, _ = cv2.Rodrigues(meta["objRot"])
        T_co[:3, :3] = rotation
        T_co[:3, 3] = np.asarray(meta["objTrans"]).reshape(3)
        T_co[1:3, :] *= -1  # OpenGL to OpenCV camera axes.
        return np.array(meta["camMat"], dtype=np.float32), T_co

    def __getitem__(self, index):
        frame_id = self.frame_ids[index]
        K, T_co = self._camera(frame_id)
        with Image.open(self.rgb_paths[frame_id]) as image:
            width, height = image.size
            size = (max(1, width // self.downscale), max(1, height // self.downscale))
            rgb = np.array(
                image.convert("RGB").resize(size, Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
        with Image.open(self.sequence_dir / "sam_seg" / f"{frame_id}.png") as image:
            labels = np.array(image.convert("RGB").resize(size, Image.Resampling.NEAREST))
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
