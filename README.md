# zarr-locker

A python package for controlling secure parallel Zarr file access.

## Requirements

Zarr v3 does not support safe parallel file access at the moment (https://github.com/zarr-developers/zarr-python/issues/1596). The Zarr development either recommends to orchestrate parallel processing before to prevent synchronous chunk access (which is always recommended), to leverage dask with chunksizes equal or larger than the Zarr chunks, or to use Icechunk together with a while loop catching a conflict (https://icechunk.io/en/v1.1.4/parallel/#uncooperative-distributed-writes).

However, this is not always possible. If dask is not involved and the chunks of the Zarr storage are larger than the processing unit, then parallel chunk access could lead to corrupt data.

## Example

In this example we demonstrate a common Zarr I/O access pattern. We start with an empty or existing Zarr storage and fill it with data written from several different processes.

### Creating empty Zarr dataset

First we define some constant variables and properties. In this example we want to create a Zarr store named "readme_example.zarr" with a single data array with a shape of (1000, 1000) and Float32 as the data type. In addition, the dataset should be sliced into (100, 100) chunks and (200, 200) shards. The processing itself requires a smaller chunksize (50, 50) and accesses the Zarr store in parallel with 8 cores.

```python
import zarr
from zarr.storage import LocalStore
import numpy as np
import multiprocessing as mp

ZARR_PATH = "readme_example.zarr"
ARRAY_SHAPE = (1000, 1000)
ARRAY_DTYPE = "float32"
CHUNK_SHAPE = (100, 100)
SHARD_SHAPE = (200, 200)
PROC_CHUNK_SIZE = 50
N_PROCS = 8
```

With these requirements in place, we can create our empty Zarr store now:

```python
store = LocalStore(ZARR_PATH)
root = zarr.open_group(store=store, mode="w", zarr_format=3)

x_arr = root.create_array(name="x",
        shape=ARRAY_SHAPE[0],
        chunks=ARRAY_SHAPE[0],
        dtype="int64",
        dimension_names=["x"],)

y_arr = root.create_array(name="y",
        shape=ARRAY_SHAPE[1],
        chunks=ARRAY_SHAPE[1],
        dtype="int64",
        dimension_names=["y"],)

data_arr = root.create_array(
    name="data",
    shape=ARRAY_SHAPE,
    dtype=ARRAY_DTYPE,
    shards=SHARD_SHAPE,
    chunks=CHUNK_SHAPE,
    dimension_names=["x", "y"]
)

x_arr[:] = np.arange(ARRAY_SHAPE[0])
y_arr[:] = np.arange(ARRAY_SHAPE[1])
data_arr[:] = np.zeros(ARRAY_SHAPE, dtype=ARRAY_DTYPE)

zarr.consolidate_metadata(ZARR_PATH)
```

The data looks like this:

![empty_array.png](./docs/imgs/empty_array.png)

### Writing in parallel

Now we simulate a process writing (50, 50) chunks of random data to the Zarr store in parallel.

```python
def create_processing_chunks():
    chunks = []
    n_chunks_rows = int(ARRAY_SHAPE[0] / PROC_CHUNK_SIZE)
    n_chunks_cols = int(ARRAY_SHAPE[1] / PROC_CHUNK_SIZE)
    for r in range(n_chunks_rows):
        min_r, max_r = r * PROC_CHUNK_SIZE, (r + 1) * PROC_CHUNK_SIZE
        for c in range(n_chunks_cols):
            min_c, max_c = c * PROC_CHUNK_SIZE, (c + 1) * PROC_CHUNK_SIZE
            chunks.append((min_r, min_c, max_r, max_c))

    return chunks


def single_process_unsafe(chunk):
    min_r, min_c, max_r, max_c = chunk
    root = zarr.open_group(ZARR_PATH, mode="r+", zarr_format=3)
    root["data"][min_r:max_r, min_c:max_c] = np.random.random((PROC_CHUNK_SIZE,
                                                               PROC_CHUNK_SIZE))


def parallel_processing_unsafe():
    chunks = create_processing_chunks()
    with mp.Pool(processes=N_PROCS) as pool:
        _ = pool.map(single_process_unsafe, chunks)


if __name__ == "__main__":
    parallel_processing_unsafe()
```

The result looks like this:

![corrupt_array.png](./docs/imgs/corrupt_array.png)

It is clearly visible, that the data has been corrupted and was not written correctly to the Zarr store.

### Using zarr-locker

With the new `zarr-locker` package, we can put a safeguard in place to prevent parallel chunk access. To do so, we need to modify our processing setup a bit. First, we add some new imports and change the single processing function:

```python
import tempfile
from functools import partial
from pathlib import Path
import xarray as xr
from eodc_zarr_locker import ZarrLocker, DatasetFrame


def single_process_safe(chunk, lock_dirpath=None, mp_lock=None):
    min_r, min_c, max_r, max_c = chunk

    ds = xr.open_zarr(ZARR_PATH, zarr_format=3)
    ds = ds.isel(x=slice(min_c, max_c), y=slice(min_r, max_r))
    fs_df = DatasetFrame.from_fs(ZARR_PATH, use_shards=True)
    with ZarrLocker(fs_df, ds, lock_dirpath, mp_lock):
        root = zarr.open_group(ZARR_PATH, mode="r+", zarr_format=3)
        root["data"][min_r:max_r, min_c:max_c] = np.random.random((PROC_CHUNK_SIZE,
                                                                   PROC_CHUNK_SIZE))
```

As you can see, there are two new input arguments to the function: `lock_dirpath` and `mp_lock`. `lock_dirpath` is a `Path` object pointing to a (temporary) folder, where all lock files generated by `zarr-locker` are stored. It is the user's responsibility to create, provide, and delete the directory before and after processing, respectively. The second argument `mp_lock` is a multiprocessing lock to ensure files within `lock_dirpath` are generated asynchronously.

`zarr-locker`'s principle is to compare the processed dataset in memory with the whole dataset on disk to figure out if there is an overlap along any dimension. Therefore, to enable safe parallel writes, we first need to create two additional objects. One object is the actual data we want to write, which needs to be wrapped into an xarray dataset (`ds` in the upper example). In our example we are working on a NumPy array level, which is why we first load the metadata of the whole Zarr dataset as an xarray dataset and then select the current processing region given by the processing chunk. The second object represents a coordinates and dimension skeleton of the whole Zarr dataset on disk and can be generated with the `zarr-locker` class `DatasetFrame`. Since our dataset is sharded, we tell the constructor to use shards as an atomic unit. Finally, we can use the `ZarrLocker` class as a context manager around the actual Zarr data write.

The next step is to modify the parallel processing function accordingly to handle the new single processsing function. For this we create the temporary lock directory and multiprocessing lock and wrap it into a partial function.

```python
def parallel_processing_safe():
    lock_dirpath = Path(tempfile.mkdtemp())
    manager = mp.Manager()
    mp_lock = manager.Lock()
    fun = partial(single_process_safe, lock_dirpath=lock_dirpath, mp_lock=mp_lock)

    chunks = create_processing_chunks()
    with mp.Pool(processes=N_PROCS) as pool:
        _ = pool.map(fun, chunks)


if __name__ == "__main__":
    parallel_processing_safe()
```

After execution, the result looks now as we would expect it:

![filled_array.png](./docs/imgs/filled_array.png)


### Notes

Since there is significant overlap between the processing chunks and shards in the example above, the overall runtime is slower, since parallel processes stall more often until one shard is available for writing again. `imap_unordered` or `map_unordered`

## Installation

The package can be installed via pip:

```bash
pip install zarr-locker
```

## Contribute

We are happy if you want to contribute. Please raise an issue explaining what
is missing or if you find a bug. We will also gladly accept pull requests
against our master branch for new features or bug fixes.

### Development setup

For development you can either use a `conda/mamba` or `uv` environment. After that you should be able to run `uv run pytest` to run the test suite.

#### uv (recommended)
Here is an example using only `uv` for creating the environment and managing dependencies.

First, install `uv`:

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

Next, create your virtual environment, e.g.

```bash
uv venv --python 3.12
```

Finally, you can add all dependencies to it:

```bash
uv pip install -r pyproject.toml -e .
```

#### mamba
Here is an example using `mamba` together with `uv` for managing dependencies.

First, install conda and set the path:

```bash
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" -O miniforge.sh
bash miniforge.sh -b -p $HOME/miniforge
export PATH="$HOME/miniforge/bin:$PATH"
```

Next, create a virtual environment:

```bash
conda create -n zarr-locker python=3.12 mamba
source activate zarr-locker
```

Install `uv` with mamba:

```bash
mamba install -c conda-forge uv
```

Finally, use `uv` to install all other dependencies and `zarr-locker` itself, e.g.:

```bash
uv pip install -r pyproject.toml -e .
```


### Guidelines

If you want to contribute please follow these steps:

- fork the `zarr-locker` repository to your account
- clone the repository
- make a new feature branch from the `zarr-locker` master branch
- add your feature
- please include tests for your contributions in one of the test directories.
  We use `pytest` so a simple function called `test_my_feature` is enough
- submit a pull request to our master branch
