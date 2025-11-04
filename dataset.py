import os
from typing import List, Optional, Tuple, Union, Any
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from utils import load_image, get_image_transforms
from PIL import Image

class BiomassDataset(Dataset):
    """Custom dataset for biomass prediction"""

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        tabular_features: List[str],
        target_cols: Optional[List[str]] = None,
        transform: Optional[Any] = None,
        is_train: bool = True
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tabular_features = tabular_features
        self.target_cols = target_cols
        self.transform = transform
        self.is_train = is_train

        # Group by image_id for training (multiple targets per image)
        if is_train and target_cols is not None:
            self.image_groups = self.df.groupby('image_path').agg({
                **{col: 'first' for col in tabular_features},
                **{col: list for col in target_cols}
            }).reset_index()

    def __len__(self) -> int:
        return len(self.df) if not self.is_train else len(self.image_groups)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, str]]:
        if self.is_train:
            # Training mode: return one sample per image with all targets
            row = self.image_groups.iloc[idx]
            img_path = row['image_path']
            tabular_data = torch.tensor(row[self.tabular_features].values.astype(np.float32))
            targets = torch.tensor([row[col][0] for col in self.target_cols], dtype=torch.float32)  # type: ignore
        else:
            # Test mode: return one sample per target
            row = self.df.iloc[idx]
            img_path = row['image_path']
            tabular_data = torch.tensor(row[self.tabular_features].values.astype(np.float32))
            targets = None

        # Load and transform image
        img_full_path = os.path.join(self.img_dir, os.path.basename(img_path))
        image = load_image(img_full_path)

        if self.transform:
            image = self.transform(image=image)['image']

        if self.is_train:
            return image, tabular_data, targets  # type: ignore
        else:
            return image, tabular_data, row['sample_id']

class TestDataset(Dataset):
    """Dataset for test predictions with TTA support"""

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        tabular_features: List[str],
        transform: Optional[Any] = None,
        tta_transforms: Optional[List[Any]] = None
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tabular_features = tabular_features
        self.transform = transform
        self.tta_transforms = tta_transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        img_path = row['image_path']
        tabular_data = torch.tensor(row[self.tabular_features].values.astype(np.float32))

        # Load and transform image
        img_full_path = os.path.join(self.img_dir, os.path.basename(img_path))
        image = load_image(img_full_path)

        if self.transform:
            # Convert to PIL Image for albumentations compatibility
            image = Image.fromarray(image)
            image = self.transform(image=image)['image']

        return image, tabular_data, row['sample_id']
