import bisect
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from xense0vla.utils import helper

from .dataset_list import get_all_tasks, sample_frame_indices
from .feature_transform import FeatureSchemaError
from .robot_dataset import GROUPED_DECODE_MAX_FRAMES, VLADataset, _uses_torchcodec, decode_grouped_video_requests


logger = helper.create_logger(__name__)

_DETERMINISTIC_FETCH_ERRORS = (
    KeyError,
    TypeError,
    AssertionError,
    AttributeError,
    NotImplementedError,
    FeatureSchemaError,
)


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
        video_backend: str | None = "torchcodec",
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
                _internal_shared_feature_transform=feature_transform is not None,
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
        self._sort_video_reads = _uses_torchcodec(video_backend)
        self._can_sort_across_chunks = (
            processor is None
            and not image_augment
            and transform is None
            and all(d._can_sort_across_chunks for d in self._datasets)
        )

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
        """Read nearby source rows together and return the batch in sampler order."""
        index_list = [int(index) for index in indices]
        if (
            len(index_list) <= 1
            or not self._has_video_inputs
            or not all(d.dataset._has_deterministic_row_format() for d in self._datasets)
        ):
            return [self[index] for index in index_list]

        locations = [self._locate_dataset(index) for index in index_list]
        frames_per_slot = [dataset.dataset._frames_per_sample() for dataset, _ in locations]
        slots = range(len(index_list))
        sort_across_chunks = self._sort_video_reads and self._can_sort_across_chunks
        chunk_order = sorted(slots, key=index_list.__getitem__) if sort_across_chunks else slots
        items = [None] * len(index_list)
        deferred_errors: dict[int, str] = {}

        def retry_failed_slot(slot: int, error_repr: str) -> None:
            if sort_across_chunks:
                deferred_errors[slot] = error_repr
            else:
                items[slot] = self._fetch_with_retries(index_list[slot], first_error_repr=error_repr)

        def process_chunk(chunk_slots: list[int]) -> None:
            if self._sort_video_reads and not sort_across_chunks:
                read_order = sorted(chunk_slots, key=index_list.__getitem__)
            else:
                read_order = chunk_slots
            prepared: dict[int, dict] = {}
            requests_by_slot: dict[int, list] = {}
            preparation_errors: dict[int, str] = {}
            for slot in read_order:
                dataset, native_idx = locations[slot]
                try:
                    raw_item, video_requests = dataset.dataset._prepare_item_and_video_requests(native_idx)
                except _DETERMINISTIC_FETCH_ERRORS:
                    prepared.clear()
                    requests_by_slot.clear()
                    raise
                except Exception as exc:
                    preparation_errors[slot] = repr(exc)
                    continue
                prepared[slot] = raw_item
                if video_requests:
                    requests_by_slot[slot] = video_requests
                del raw_item, video_requests

            failed_errors: dict[int, Exception] = {}
            decoded_by_slot, failed_slots = decode_grouped_video_requests(requests_by_slot, failed_errors=failed_errors)
            try:
                for slot in sorted(chunk_slots):
                    if slot in preparation_errors:
                        retry_failed_slot(slot, preparation_errors.pop(slot))
                        continue
                    if slot in failed_slots:
                        prepared.pop(slot, None)
                        decoded_by_slot.pop(slot, None)
                        error = failed_errors.pop(slot, None)
                        if isinstance(error, _DETERMINISTIC_FETCH_ERRORS):
                            raise error
                        error_repr = repr(error) if error is not None else "RuntimeError('Video decode failed')"
                        del error
                        retry_failed_slot(slot, error_repr)
                        continue

                    dataset, _ = locations[slot]
                    raw_item = prepared.pop(slot)
                    decoded_frames = decoded_by_slot.pop(slot, None)
                    error_repr = None
                    try:
                        raw_item = dataset.dataset._finalize_item(raw_item, decoded_frames)
                        items[slot] = _attach_rep_id(dataset.transform_raw_item(raw_item), dataset.data_name)
                    except _DETERMINISTIC_FETCH_ERRORS:
                        raise
                    except Exception as exc:
                        error_repr = repr(exc)
                    finally:
                        del raw_item, decoded_frames
                    if error_repr is not None:
                        retry_failed_slot(slot, error_repr)
            finally:
                prepared.clear()
                requests_by_slot.clear()
                decoded_by_slot.clear()
                failed_errors.clear()

        chunk_slots: list[int] = []
        chunk_frames = 0
        for slot in chunk_order:
            frames = frames_per_slot[slot]
            if chunk_slots and chunk_frames + frames > GROUPED_DECODE_MAX_FRAMES:
                process_chunk(chunk_slots)
                chunk_slots = []
                chunk_frames = 0
            chunk_slots.append(slot)
            chunk_frames += frames
        if chunk_slots:
            process_chunk(chunk_slots)
        # The stock pipeline can finalize out of order, but replacements draw from the worker RNG.
        for slot in sorted(deferred_errors):
            items[slot] = self._fetch_with_retries(index_list[slot], first_error_repr=deferred_errors[slot])
        return items

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._fetch_with_retries(idx)

    def _fetch_with_retries(self, idx: int, *, first_error_repr: str | None = None) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        max_retries = 20
        attempts = 0
        cur = idx
        last_error_repr = ""

        def advance_retry(cur_idx: int, error_repr: str, attempt: int) -> int:
            dataset, _ = self._locate_dataset(cur_idx)
            logger.warning(
                "Sample fetch retry %d/%d failed on dataset %s (idx=%d): %s",
                attempt, max_retries, dataset.dataset.repo_id, cur_idx, error_repr,
            )
            return int(np.random.randint(0, len(self)))

        if first_error_repr is not None:
            attempts = 1
            last_error_repr = first_error_repr
            cur = advance_retry(cur, last_error_repr, attempts)

        while attempts < max_retries:
            try:
                return self.getdata(cur)
            except _DETERMINISTIC_FETCH_ERRORS:
                # Deterministic schema/config/code bugs must fail fast instead of
                # silently dropping sub-datasets and skewing sampling weights.
                raise
            except Exception as exc:
                attempts += 1
                last_error_repr = repr(exc)
            cur = advance_retry(cur, last_error_repr, attempts)

        raise RuntimeError(
            f"Failed to fetch a valid item starting from idx={idx} after {attempts} attempts. "
            f"Last error: {last_error_repr}"
        )
