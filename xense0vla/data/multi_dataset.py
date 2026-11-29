import bisect
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from xense0vla.utils import helper

from .dataset_list import get_all_tasks, sample_frame_indices
from .robot_dataset import GROUPED_DECODE_MAX_FRAMES, VLADataset, decode_grouped_video_requests


logger = helper.create_logger(__name__)

_DETERMINISTIC_FETCH_ERRORS = (KeyError, TypeError, AssertionError, AttributeError, NotImplementedError)


def _attach_rep_id(item, data_name: str):
    if isinstance(item, list):
        if len(item) != 1:
            raise ValueError("Expected a single item from the dataset.")
        item[0]["rep_id"] = data_name
    else:
        item["rep_id"] = data_name
    return item


class MultiVLADataset(Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        repo_file: str,
        dataset_config,
        robot_config_root,
        config=None,
        processor=None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerances_s: dict | None = None,
        video_backend: str = "torchcodec",
        chunk_size: int = 20,
        do_nomalize=True,
        disabled_image_features=False,
        return_item=False,
        transform=None,
        prompt_type="global",
        image_augment=False,
        return_raw_images=False,
    ):

        self.config = config
        self.processor = processor
        self.return_item = return_item

        data_names, repo_ids, sampling_ratios = get_all_tasks(repo_file, with_sampling_ratios=True)
        self.data_names, self.repo_ids = data_names, repo_ids
        self.sampling_ratios = sampling_ratios
        self.sampling_seed = getattr(dataset_config, "sampling_seed", 42)
        # super().__init__()
        self.tolerances_s = tolerances_s if tolerances_s else dict.fromkeys(repo_ids, 0.0001)
        # Construct the underlying datasets passing everything but `transform` and `delta_timestamps` which
        # are handled by this class.

        self.feature_transforms = {}

        if prompt_type != "global":
            raise ValueError("Task prompts must use prompt_type='global'; subtasks are separate prediction targets.")
        _datasets = []
        for i, repo_id in tqdm(enumerate(repo_ids), desc="Initializing datasets", total=len(repo_ids)):
            feature_transform = self.feature_transforms.get(self.data_names[i])
            dataset = VLADataset(
                repo_id,
                self.data_names[i],
                dataset_config,
                robot_config_root,
                config,
                processor,
                video_backend=video_backend,
                chunk_size=chunk_size,
                do_nomalize=do_nomalize,
                return_item=return_item,
                disabled_image_features=disabled_image_features,
                feature_transform=feature_transform,
                transform=transform,
                image_augment=image_augment,
                return_raw_images=return_raw_images,
            )
            self.feature_transforms.setdefault(self.data_names[i], dataset.feature_transform)
            _datasets.append(dataset)

        self._datasets = _datasets

        self.frame_indices = []
        self.dataset_num_frames = []
        dataset_start_index = []
        start_index = 0
        for dataset, repo_id, ratio in zip(self._datasets, repo_ids, sampling_ratios):
            raw_count = dataset.dataset.num_frames
            indices = sample_frame_indices(raw_count, ratio, seed=self.sampling_seed, dataset_id=repo_id)
            sampled_count = raw_count if indices is None else len(indices)
            self.frame_indices.append(indices)
            self.dataset_num_frames.append(sampled_count)
            dataset_start_index.append(start_index)
            start_index += sampled_count
            logger.info(f"Dataset {repo_id}: sampling_ratio={ratio:g}, frames={raw_count} -> {sampled_count}")
        self.dataset_start_index = dataset_start_index
        self._num_frames = start_index
        self._has_video_inputs = any(d.dataset._has_video_inputs() for d in self._datasets)

    @property
    def num_frames(self) -> int:
        """Number of samples/frames."""
        return self._num_frames

    @property
    def raw_num_frames(self) -> int:
        """Frame count before applying per-dataset sampling ratios."""
        return sum(d.dataset.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        """Source episode count; ratios select frame starts, not whole episodes."""
        return sum(d.dataset.num_episodes for d in self._datasets)

    def __len__(self):
        return self.num_frames

    def _locate_dataset(self, idx: int) -> tuple[VLADataset, int]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        # Determine which dataset to get an item from based on the index.
        dataset_idx = bisect.bisect_right(self.dataset_start_index, idx) - 1
        dataset = self._datasets[dataset_idx]
        local_idx = idx - self.dataset_start_index[dataset_idx]
        frame_indices = self.frame_indices[dataset_idx]
        native_idx = local_idx if frame_indices is None else int(frame_indices[local_idx])
        return dataset, native_idx

    def getdata(self, idx: int) -> dict[str, torch.Tensor]:
        dataset, native_idx = self._locate_dataset(idx)
        item = dataset.getitem(native_idx)
        return _attach_rep_id(item, dataset.data_name)

    def __getitems__(self, indices):
        """Batch-decode shared video files in frame-budgeted chunks while preserving sampler order."""
        index_list = [int(index) for index in indices]
        if len(index_list) <= 1 or not self._has_video_inputs:
            return [self[index] for index in index_list]

        total_len = len(self)
        for index in index_list:
            if index < 0 or index >= total_len:
                raise IndexError(f"Index {index} out of bounds.")

        items = []
        prepared: dict[int, tuple[VLADataset, dict]] = {}
        requests_by_slot: dict[int, list] = {}
        failed_slots: set[int] = set()
        chunk_indices: list[int] = []
        chunk_frames = 0

        def flush_chunk() -> None:
            nonlocal chunk_frames
            if not chunk_indices:
                return
            decoded_by_slot, decode_failed = decode_grouped_video_requests(requests_by_slot)
            failed_slots.update(decode_failed)
            for slot_idx, index in enumerate(chunk_indices):
                if slot_idx in failed_slots:
                    prepared.pop(slot_idx, None)
                    items.append(self[index])
                    continue
                dataset, raw_item = prepared.pop(slot_idx)
                try:
                    raw_item = dataset.dataset._finalize_item(raw_item, decoded_by_slot.pop(slot_idx, None))
                    item = dataset.transform_raw_item(raw_item)
                    items.append(_attach_rep_id(item, dataset.data_name))
                except _DETERMINISTIC_FETCH_ERRORS:
                    raise
                except Exception:
                    items.append(self[index])
            prepared.clear()
            requests_by_slot.clear()
            failed_slots.clear()
            chunk_indices.clear()
            chunk_frames = 0

        for index in index_list:
            dataset, native_idx = self._locate_dataset(index)
            if not chunk_indices and not dataset.dataset._has_video_inputs():
                items.append(self[index])
                continue
            slot_idx = len(chunk_indices)
            chunk_indices.append(index)
            try:
                raw_item, video_requests = dataset.dataset._prepare_item_and_video_requests(native_idx)
            except _DETERMINISTIC_FETCH_ERRORS:
                raise
            except Exception:
                failed_slots.add(slot_idx)
                continue
            prepared[slot_idx] = (dataset, raw_item)
            if video_requests:
                requests_by_slot[slot_idx] = video_requests
                chunk_frames += sum(len(req.query_ts) for req in video_requests)
            else:
                chunk_frames += max(1, len(dataset.dataset.selected_camera_keys))
            if chunk_frames >= GROUPED_DECODE_MAX_FRAMES:
                flush_chunk()

        flush_chunk()
        return items

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:

        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        max_retries = 20
        attempts = 0
        cur = idx
        last_err = None
        while attempts < max_retries:
            try:
                return self.getdata(cur)
            except _DETERMINISTIC_FETCH_ERRORS:
                # Deterministic schema/config/code bugs must fail fast instead of
                # silently dropping sub-datasets and skewing sampling weights.
                raise
            except Exception as e:
                last_err = e
                attempts += 1
                dataset_idx = bisect.bisect_right(self.dataset_start_index, cur) - 1
                dataset = self._datasets[dataset_idx]
                logger.warning(
                    "Sample fetch retry %d/%d failed on dataset %s (idx=%d): %r",
                    attempts,
                    max_retries,
                    dataset.dataset.repo_id,
                    cur,
                    last_err,
                )
                cur = int(np.random.randint(0, len(self)))
                continue

        raise RuntimeError(
            f"Failed to fetch a valid item starting from idx={idx} after {attempts} attempts. "
            f"Last error: {repr(last_err)}"
        )
