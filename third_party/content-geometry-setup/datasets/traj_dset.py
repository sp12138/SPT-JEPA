import abc
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Optional, Sequence, List
from torch.utils.data import Dataset, Subset
from torch import default_generator, randperm
from einops import rearrange

# https://github.com/JaidedAI/EasyOCR/issues/1243
def _accumulate(iterable, fn=lambda x, y: x + y):
    "Return running totals"
    it = iter(iterable)
    try:
        total = next(it)
    except StopIteration:
        return
    yield total
    for element in it:
        total = fn(total, element)
        yield total

class TrajDataset(Dataset, abc.ABC):
    @abc.abstractmethod
    def get_seq_length(self, idx):
        """
        Returns the length of the idx-th trajectory.
        """
        raise NotImplementedError

class TrajSubset(TrajDataset, Subset):
    """
    Subset of a trajectory dataset at specified indices.

    Args:
        dataset (TrajectoryDataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
    """
    def __init__(self, dataset: TrajDataset, indices: Sequence[int]):
        Subset.__init__(self, dataset, indices)

    def get_seq_length(self, idx):
        return self.dataset.get_seq_length(self.indices[idx])

    def get_frames(self, idx, frames):
        return self.dataset.get_frames(self.indices[idx], frames)

    def __getattr__(self, name):
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class TrajSlicerDataset(TrajDataset):
    def __init__(
        self,
        dataset: TrajDataset,
        num_frames: int,
        frameskip: int = 1,
        process_actions: str = "concat",
        return_index: bool = False,
    ):
        self.dataset = dataset
        self.num_frames = num_frames
        self.frameskip = frameskip
        # When True, __getitem__ also returns [episode_id, start_frame] (long tensor), where
        # episode_id indexes the wrapped dataset and start_frame is the raw (pre-frameskip) frame.
        self.return_index = return_index
        self.slices = []
        for i in range(len(self.dataset)): 
            T = self.dataset.get_seq_length(i)
            if T - num_frames < 0:
                print(f"Ignored short sequence #{i}: len={T}, num_frames={num_frames}")
            else:
                self.slices += [
                    (i, start, start + num_frames * self.frameskip)
                    for start in range(T - num_frames * frameskip + 1)
                ]  # slice indices follow convention [start, end)
        # randomly permute the slices
        self.slices = np.random.permutation(self.slices)
        
        self.proprio_dim = self.dataset.proprio_dim
        if process_actions == "concat":
            self.action_dim = self.dataset.action_dim * self.frameskip
        else:
            self.action_dim = self.dataset.action_dim

        self.state_dim = self.dataset.state_dim


    def get_seq_length(self, idx: int) -> int:
        return self.num_frames

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        i, start, end = self.slices[idx]
        frames = list(range(int(start), int(end)))
        obs, act, state, _ = self.dataset.get_frames(i, frames)
        for k, v in obs.items():
            obs[k] = v[::self.frameskip]
        state = state[::self.frameskip]
        act = rearrange(act, "(n f) d -> n (f d)", n=self.num_frames)  # concat actions
        if self.return_index:
            index = torch.tensor([int(i), int(start)], dtype=torch.long)
            return tuple([obs, act, state, index])
        return tuple([obs, act, state])


class EpisodeGroupedSampler(torch.utils.data.Sampler):
    """Batch sampler (use as `batch_sampler=`) that groups windows by episode.

    Each batch holds `batch_size // windows_per_episode` episodes and `windows_per_episode`
    windows from each, ordered episode-major (reshape to (E, W) to recover the grouping). The
    start frames of one episode's windows are at least `min_gap_frames` raw frames apart when
    the episode has room for that; otherwise they are spread as evenly as possible (and repeat
    only if the episode has fewer than W windows). `slicer` must be a TrajSlicerDataset.

    One epoch has `batches_per_epoch` batches (default `len(slicer) // batch_size`, rounded up
    when `drop_last=False`), which matches the update count of a plain shuffled loader. Episodes
    are drawn by cycling through a fresh permutation each time the pool is exhausted, so every
    episode is used equally often (a plain loader weights episodes by their length).
    The batches of epoch e depend only on (seed, e); call `set_epoch(e)` to reshuffle.
    """

    def __init__(
        self,
        slicer: "TrajSlicerDataset",
        batch_size: int,
        windows_per_episode: int,
        min_gap_frames: int,
        seed: int = 0,
        drop_last: bool = True,
        batches_per_epoch: Optional[int] = None,
    ):
        if windows_per_episode < 1 or batch_size % windows_per_episode != 0:
            raise ValueError("batch_size must be a positive multiple of windows_per_episode")
        if min_gap_frames < 1:
            raise ValueError("min_gap_frames must be at least 1")
        self.slicer = slicer
        self.batch_size = batch_size
        self.windows_per_episode = windows_per_episode
        self.min_gap_frames = min_gap_frames
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.sampler = self  # lets accelerate's loader forward set_epoch to this object
        self.episodes_per_batch = batch_size // windows_per_episode

        # Map (episode, start) to the slicer index. The slicer holds every start 0..S-1 of an
        # episode in shuffled order, so sort by (episode, start) and index by offset.
        sl = np.asarray(slicer.slices)
        order = np.lexsort((sl[:, 1], sl[:, 0]))
        eps = sl[order, 0]
        starts = sl[order, 1]
        self.episodes, first, counts = np.unique(eps, return_index=True, return_counts=True)
        within = np.arange(len(eps)) - np.repeat(first, counts)
        if not np.array_equal(starts, within):
            raise ValueError("slicer windows of an episode must have consecutive start frames")
        self._order = order
        self._first = first
        self._counts = counts
        if len(self.episodes) < self.episodes_per_batch:
            raise ValueError("fewer episodes than episodes per batch")

        n = len(slicer) // batch_size if drop_last else -(-len(slicer) // batch_size)
        self.batches_per_epoch = n if batches_per_epoch is None else int(batches_per_epoch)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.batches_per_epoch

    def _pick_starts(self, rng, n_windows):
        """Start frames (sorted) for W windows of an episode with `n_windows` valid starts."""
        W, g = self.windows_per_episode, self.min_gap_frames
        if W == 1:
            return np.array([rng.integers(n_windows)])
        slack = n_windows - 1 - (W - 1) * g  # free room once the W-1 gaps of size g are laid out
        if slack >= 0:
            # uniform over all start sets with gaps >= g: choose W distinct values among
            # n_windows - (W - 1) * (g - 1), then stretch each gap by g - 1
            c = np.sort(rng.choice(n_windows - (W - 1) * (g - 1), size=W, replace=False))
            return c + np.arange(W) * (g - 1)
        # Too short for the requested gap: spread as evenly as possible.
        return np.round(np.linspace(0, n_windows - 1, W)).astype(np.int64)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        pool = np.empty(0, dtype=np.int64)
        E = self.episodes_per_batch
        for _ in range(len(self)):
            while len(pool) < E:
                pool = np.concatenate([pool, rng.permutation(len(self.episodes))])
            chosen, pool = pool[:E], pool[E:]
            batch = []
            for e in chosen:
                starts = self._pick_starts(rng, int(self._counts[e]))
                batch.extend(int(x) for x in self._order[self._first[e] + starts])
            yield batch


def random_split_traj(
    dataset: TrajDataset,
    lengths: Sequence[int],
    generator: Optional[torch.Generator] = default_generator,
) -> List[TrajSubset]:
    if sum(lengths) != len(dataset):  # type: ignore[arg-type]
        raise ValueError(
            "Sum of input lengths does not equal the length of the input dataset!"
        )

    indices = randperm(sum(lengths), generator=generator).tolist()
    print(
        [
            indices[offset - length : offset]
            for offset, length in zip(_accumulate(lengths), lengths)
        ]
    )
    return [
        TrajSubset(dataset, indices[offset - length : offset])
        for offset, length in zip(_accumulate(lengths), lengths)
    ]


def split_traj_datasets(dataset, train_fraction=0.95, random_seed=42):
    dataset_length = len(dataset)
    lengths = [
        int(train_fraction * dataset_length),
        dataset_length - int(train_fraction * dataset_length),
    ]
    train_set, val_set = random_split_traj(
        dataset, lengths, generator=torch.Generator().manual_seed(random_seed)
    )
    return train_set, val_set


def get_train_val_sliced(
    traj_dataset: TrajDataset,
    train_fraction: float = 0.9,
    random_seed: int = 42,
    num_frames: int = 10,
    frameskip: int = 1,
):
    train, val = split_traj_datasets(
        traj_dataset,
        train_fraction=train_fraction,
        random_seed=random_seed,
    )
    train_slices = TrajSlicerDataset(train, num_frames, frameskip)
    val_slices = TrajSlicerDataset(val, num_frames, frameskip)
    return train, val, train_slices, val_slices