import fcntl
import threading
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import pandas as pd
import xarray as xr
import zarr


def chunk_idxs_to_id(*args: int) -> str:
    return ".".join([str(arg) for arg in args])


class CoordData:
    def __init__(self, name: str, data: Any, chunksize: int | None = None) -> None:  # noqa: ANN401
        self.name = name
        self.data = data
        self.chunksize = chunksize

        self._chunk_data = (
            np.arange(0, len(self.data) + self.chunksize, self.chunksize)
            if chunksize is not None
            else None
        )

    def get_data_index(self) -> pd.Index:
        return pd.Index(self.data)

    def get_chunk_index(self) -> pd.Index | None:
        if self._chunk_data is not None:
            intervals = [
                (self._chunk_data[i - 1], self._chunk_data[i])
                for i in range(1, len(self._chunk_data))
            ]
            return pd.IntervalIndex.from_tuples(intervals, closed="left")

        return None


class DataArrayFrame:
    def __init__(self, name: str, **coords: CoordData) -> None:
        self.name = name
        self._coords = coords

    @property
    def dim_names(self) -> list[str]:
        return list(self._coords.keys())

    @classmethod
    def from_dar(
        cls, dar: xr.DataArray, chunks: tuple[int], name: str | None = None
    ) -> "DataArrayFrame":
        name = dar.name or name
        dim_names = dar.dims
        coords = {}
        for i, dim_name in enumerate(dim_names):
            chunksize = None if chunks is None else chunks[i]
            coords[dim_name] = CoordData(dim_name, dar[dim_name].data, chunksize)

        return cls(name, **coords)

    def __getitem__(self, item: str) -> CoordData:
        return self._coords[item]


class DatasetFrame:
    def __init__(self, **dars: DataArrayFrame) -> None:
        self._dars = dars

    @property
    def var_names(self) -> list[str]:
        return list(self._dars.keys())

    @classmethod
    def from_xr_ds(
        cls, ds: xr.Dataset, chunks: Mapping[str, tuple] | None = None
    ) -> "DatasetFrame":
        var_names = list(ds.data_vars)
        dars = {}
        for var_name in var_names:
            dar_chunks = None if chunks is None else chunks[var_name]
            dars[var_name] = DataArrayFrame.from_dar(ds[var_name], dar_chunks)

        return cls(**dars)

    @classmethod
    def from_fs(
        cls, store_or_path: Path, path: str | None = None, *, use_shards: bool = True
    ) -> "DatasetFrame":
        zarr_ds = xr.open_datatree(store_or_path, engine="zarr", decode_coords="all")
        if path is not None:
            zarr_ds = zarr_ds[path]
        # fetch chunks with zarr, not dask
        var_names = list(zarr_ds.data_vars)
        zs = zarr.open(store_or_path, path=path)
        chunks = {}
        for var_name in var_names:
            chunks[var_name] = (
                zs[var_name].shards if use_shards else zs[var_name].chunks
            )

        return cls.from_xr_ds(zarr_ds, chunks)

    def __getitem__(self, item: str) -> DataArrayFrame:
        return self._dars[item]


class ZarrLocker:
    def __init__(
        self,
        fs_df: DatasetFrame,
        ds: xr.Dataset,
        lock_dirpath: Path,
        mp_lock: threading.Lock,
    ) -> Self:
        self._fs_dsf = fs_df
        self._mem_dsf = DatasetFrame.from_xr_ds(ds)
        self._lock_dirpath = lock_dirpath
        self._lock = mp_lock
        self._lock_filepaths = []
        self._lock_handles = []

        self._validate_dsfs()

        for var_name in self._mem_dsf.var_names:
            chunks_id = self._get_chunks_id(var_name)
            var_dirpath = lock_dirpath / var_name
            var_dirpath.mkdir(exist_ok=True, parents=True)
            self._lock_filepaths = [
                var_dirpath / f"{chunk_id}.lock" for chunk_id in chunks_id
            ]

        self.lock()

    def _validate_dsfs(self) -> None:
        for var_name in self._mem_dsf.var_names:
            mem_daf = self._mem_dsf[var_name]
            fs_daf = self._fs_dsf[var_name]
            if mem_daf.dim_names != fs_daf.dim_names:
                err_msg = (
                    f"Dimensions  of data variable '{var_name}' "
                    f"({mem_daf.dim_names})"
                    " do not match dimensions stored on the "
                    f"filesystem ({fs_daf.dim_names})."
                )
                raise OSError(err_msg)

    def _get_chunks_id(self, var_name: str) -> list[str]:
        mem_daf = self._mem_dsf[var_name]
        fs_daf = self._fs_dsf[var_name]
        chunks_idxs = []
        for dim_name in mem_daf.dim_names:
            dim_index = fs_daf[dim_name].get_data_index()
            dim_idxs = dim_index.get_indexer(mem_daf[dim_name].data)
            chunk_index = fs_daf[dim_name].get_chunk_index()
            chunk_idxs = chunk_index.get_indexer(dim_idxs)
            chunk_idxs = np.unique(chunk_idxs)
            chunk_idxs = chunk_idxs[chunk_idxs != -1]
            chunks_idxs.append(chunk_idxs.tolist())
        chunks_idxs = product(*chunks_idxs)
        return [chunk_idxs_to_id(*chunk_idxs) for chunk_idxs in chunks_idxs]

    def lock(self) -> None:
        self._lock.acquire()
        for path in self._lock_filepaths:
            f = path.open("w")
            fcntl.flock(f, fcntl.LOCK_EX)
            self._lock_handles.append(f)
        self._lock.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for f in self._lock_handles:
            f.close()


if __name__ == "__main__":
    pass
