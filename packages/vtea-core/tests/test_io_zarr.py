import numpy as np
import pytest

from vtea_core.data import ChunkedVolumeDataset, InMemoryVolumeDataset
from vtea_core.io import open_volume, read_zarr, store, write_zarr


def test_write_and_read_in_memory_dataset_round_trip(tmp_path):
    array = np.random.default_rng(0).random((2, 3, 8, 10)).astype(np.float32)
    ds = InMemoryVolumeDataset(array)
    path = tmp_path / "volume.zarr"

    write_zarr(ds, path)
    loaded = read_zarr(path)

    assert isinstance(loaded, ChunkedVolumeDataset)
    assert loaded.shape == array.shape
    np.testing.assert_array_equal(loaded.to_numpy(), array)


def test_write_and_read_chunked_dataset_round_trip(tmp_path):
    import dask.array as da

    array = np.arange(2 * 4 * 6 * 6, dtype=np.int32).reshape(2, 4, 6, 6)
    ds = ChunkedVolumeDataset(da.from_array(array, chunks=(1, 2, 3, 3)))
    path = tmp_path / "chunked.zarr"

    write_zarr(ds, path)
    loaded = read_zarr(path)

    np.testing.assert_array_equal(loaded.to_numpy(), array)


def test_open_volume_dispatches_zarr_by_extension(tmp_path):
    array = np.zeros((1, 1, 4, 5), dtype=np.uint8)
    path = tmp_path / "volume.zarr"
    write_zarr(InMemoryVolumeDataset(array), path)

    loaded = open_volume(path)
    assert loaded.shape == (1, 1, 4, 5)


def test_open_volume_dispatches_zarr_by_marker_file_without_extension(tmp_path):
    array = np.zeros((1, 1, 4, 5), dtype=np.uint8)
    path = tmp_path / "some_directory"
    write_zarr(InMemoryVolumeDataset(array), path)
    assert (path / ".zarray").exists() or (path / ".zgroup").exists() or (path / "zarr.json").exists()

    loaded = open_volume(path)
    assert loaded.shape == (1, 1, 4, 5)


def test_zarr_rejects_non_4d_array(tmp_path):
    import dask.array as da

    path = tmp_path / "bad.zarr"
    da.zeros((3, 4, 5), chunks=(1, 2, 2)).to_zarr(str(path))

    with pytest.raises(ValueError, match="4D"):
        read_zarr(path)


# ---- the same store from zarr 2 and zarr 3 ----------------------------------------------------


def _metadata(path):
    import json

    return json.loads((path / ".zarray").read_text())


@pytest.mark.parametrize("name", ["zstd", "lz4", "none"])
def test_every_write_path_gives_a_format_2_store(tmp_path, name):
    """Whichever zarr is installed: format 2 metadata, nested chunk keys, the named codec."""
    array = np.arange(2 * 4 * 6 * 6, dtype=np.uint16).reshape(2, 4, 6, 6)
    group = store.create_group(tmp_path / "group.zarr", overwrite=True)
    target = store.create_array(
        group, "0", shape=array.shape, dtype=array.dtype, chunks=(1, 2, 3, 3), compressor_name=name
    )
    store.write_region(target, (slice(None),) * 4, array)
    store.write_dask(array, tmp_path / "plain.zarr", chunks=(1, 2, 3, 3), compressor_name=name)

    for path in (tmp_path / "group.zarr" / "0", tmp_path / "plain.zarr"):
        found = _metadata(path)
        assert found["zarr_format"] == 2 and found["dimension_separator"] == "/"
        assert (path / "1" / "1" / "1" / "1").is_file()
        if name == "none":
            assert found["compressor"] is None
        else:
            assert found["compressor"]["id"] == "blosc" and found["compressor"]["cname"] == name
        np.testing.assert_array_equal(store.read_dask(path).compute(), array)
    assert not list(tmp_path.rglob("zarr.json"))


def test_a_group_can_be_reopened_and_an_array_replaced(tmp_path):
    path = tmp_path / "group.zarr"
    store.set_attrs(store.create_group(path), {"kept": 1})
    for value in (1, 2):
        group = store.create_group(path)
        target = store.create_array(group, "a", shape=(4, 4), dtype=np.uint8, chunks=(2, 2))
        store.write_region(target, (slice(None), slice(None)), np.full((4, 4), value))
    group = store.open_group(path)
    assert store.group_attrs(group)["kept"] == 1
    assert (store.read_region(group["a"], (slice(0, 2), slice(0, 2))) == 2).all()


def test_uneven_chunks_and_a_component_are_written_whole(tmp_path):
    import dask.array as da

    array = np.arange(1, 71, dtype=np.uint8).reshape(7, 10)
    path = tmp_path / "v.zarr"
    store.write_dask(da.from_array(array, chunks=((3, 1, 3), (4, 6))), path, component="a/b")
    np.testing.assert_array_equal(store.read_dask(path, component="a/b").compute(), array)
