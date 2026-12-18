"""Pure-Python AstroNet TFRecord -> HDF5 converter (zero TensorFlow runtime required).

Reads Google Research's official pre-computed Kepler DR24 TFRecord shards
(train-0000?-of-00008, val-00000-of-00001, test-00000-of-00001), parses tf.train.Example
wire protobufs directly, and joins every TCE onto our leakage-free kepid-grouped splits.
"""

from __future__ import annotations

import argparse
import logging
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging

logger = logging.getLogger(__name__)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire_type: {wire_type}")


def _decode_feature(buf: bytes) -> Any:
    """Decode a tf.train.Feature protobuf message into list[bytes|float|int]."""
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type != 2:
            pos = _skip_field(buf, pos, wire_type)
            continue
        length, pos = _read_varint(buf, pos)
        sub = buf[pos : pos + length]
        pos += length

        if field_num == 1:  # BytesList
            out_bytes: list[bytes] = []
            sp = 0
            while sp < len(sub):
                stag, sp = _read_varint(sub, sp)
                swt = stag & 0x07
                if (stag >> 3) == 1 and swt == 2:
                    blen, sp = _read_varint(sub, sp)
                    out_bytes.append(sub[sp : sp + blen])
                    sp += blen
                else:
                    sp = _skip_field(sub, sp, swt)
            return out_bytes

        if field_num == 2:  # FloatList
            out_floats: list[float] = []
            sp = 0
            while sp < len(sub):
                stag, sp = _read_varint(sub, sp)
                swt = stag & 0x07
                if (stag >> 3) == 1 and swt == 2:  # packed repeated float
                    plen, sp = _read_varint(sub, sp)
                    arr = np.frombuffer(sub[sp : sp + plen], dtype="<f4")
                    return arr.copy()
                elif (stag >> 3) == 1 and swt == 5:  # unpacked float
                    out_floats.append(struct.unpack("<f", sub[sp : sp + 4])[0])
                    sp += 4
                else:
                    sp = _skip_field(sub, sp, swt)
            return np.asarray(out_floats, dtype=np.float32)

        if field_num == 3:  # Int64List
            out_ints: list[int] = []
            sp = 0
            while sp < len(sub):
                stag, sp = _read_varint(sub, sp)
                swt = stag & 0x07
                if (stag >> 3) == 1 and swt == 2:  # packed repeated int64
                    plen, sp = _read_varint(sub, sp)
                    end = sp + plen
                    while sp < end:
                        val, sp = _read_varint(sub, sp)
                        if val >= (1 << 63):
                            val -= 1 << 64
                        out_ints.append(val)
                elif (stag >> 3) == 1 and swt == 0:  # unpacked int64
                    val, sp = _read_varint(sub, sp)
                    if val >= (1 << 63):
                        val -= 1 << 64
                    out_ints.append(val)
                else:
                    sp = _skip_field(sub, sp, swt)
            return out_ints
    return None


def parse_tf_example(payload: bytes) -> dict[str, Any]:
    """Decode a serialized tf.train.Example payload into a Python dict."""
    features: dict[str, Any] = {}
    pos = 0
    n = len(payload)
    while pos < n:
        tag, pos = _read_varint(payload, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:  # Features
            flen, pos = _read_varint(payload, pos)
            fbuf = payload[pos : pos + flen]
            pos += flen
            fp = 0
            while fp < len(fbuf):
                ftag, fp = _read_varint(fbuf, fp)
                fwt = ftag & 0x07
                if (ftag >> 3) == 1 and fwt == 2:  # map<string, Feature> entry
                    elen, fp = _read_varint(fbuf, fp)
                    ebuf = fbuf[fp : fp + elen]
                    fp += elen
                    ep = 0
                    key = ""
                    val = None
                    while ep < len(ebuf):
                        etag, ep = _read_varint(ebuf, ep)
                        efn = etag >> 3
                        ewt = etag & 0x07
                        if efn == 1 and ewt == 2:
                            klen, ep = _read_varint(ebuf, ep)
                            key = ebuf[ep : ep + klen].decode("utf-8")
                            ep += klen
                        elif efn == 2 and ewt == 2:
                            vlen, ep = _read_varint(ebuf, ep)
                            val = _decode_feature(ebuf[ep : ep + vlen])
                            ep += vlen
                        else:
                            ep = _skip_field(ebuf, ep, ewt)
                    if key:
                        features[key] = val
                else:
                    fp = _skip_field(fbuf, fp, fwt)
        else:
            pos = _skip_field(payload, pos, wire_type)
    return features


def iter_tfrecord(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed tf.train.Example dictionaries from an uncompressed TFRecord file."""
    with path.open("rb") as fh:
        while True:
            len_bytes = fh.read(8)
            if not len_bytes:
                break
            length = struct.unpack("<Q", len_bytes)[0]
            fh.read(4)  # masked CRC32C of length
            payload = fh.read(length)
            fh.read(4)  # masked CRC32C of data
            yield parse_tf_example(payload)


def encode_simple_tf_example(
    global_view: np.ndarray,
    local_view: np.ndarray,
    kepid: int,
    tce_plnt_num: int,
    av_training_set: str,
) -> bytes:
    """Encode a minimal tf.train.Example (used for unit tests and round-trip verification)."""

    def _varint(val: int) -> bytes:
        out = bytearray()
        if val < 0:
            val += 1 << 64
        while True:
            b = val & 0x7F
            val >>= 7
            if val:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _len_delim(field_num: int, data: bytes) -> bytes:
        return _varint((field_num << 3) | 2) + _varint(len(data)) + data

    def _float_feature(arr: np.ndarray) -> bytes:
        raw = np.asarray(arr, dtype="<f4").tobytes()
        float_list = _len_delim(1, raw)
        return _len_delim(2, float_list)

    def _int_feature(val: int) -> bytes:
        int_list = _varint((1 << 3) | 0) + _varint(val)
        return _len_delim(3, int_list)

    def _bytes_feature(text: str) -> bytes:
        bytes_list = _len_delim(1, text.encode("utf-8"))
        return _len_delim(1, bytes_list)

    def _map_entry(key: str, feat_bytes: bytes) -> bytes:
        return _len_delim(1, key.encode("utf-8")) + _len_delim(2, feat_bytes)

    entries = b"".join(
        [
            _len_delim(1, _map_entry("global_view", _float_feature(global_view))),
            _len_delim(1, _map_entry("local_view", _float_feature(local_view))),
            _len_delim(1, _map_entry("kepid", _int_feature(kepid))),
            _len_delim(1, _map_entry("tce_plnt_num", _int_feature(tce_plnt_num))),
            _len_delim(1, _map_entry("av_training_set", _bytes_feature(av_training_set))),
        ]
    )
    return _len_delim(1, entries)


def write_tfrecord(path: Path, payloads: list[bytes]) -> None:
    """Write uncompressed TFRecord payloads (placeholder zero CRCs for synthetic tests)."""
    with path.open("wb") as fh:
        for p in payloads:
            fh.write(struct.pack("<Q", len(p)))
            fh.write(struct.pack("<I", 0))
            fh.write(p)
            fh.write(struct.pack("<I", 0))


def convert_tfrecords_to_hdf5(
    tfrecord_dir: Path,
    splits_parquet: Path,
    output_h5: Path,
) -> dict[str, int]:
    """Convert AstroNet DR24 TFRecord shards into a kepid-leakage-free HDF5 archive."""
    splits_df = pd.read_parquet(splits_parquet)
    split_lookup = {
        str(row.tce_id): (str(row.split), str(row.random_tce_split), int(row.label), str(row.av_training_set))
        for row in splits_df.itertuples(index=False)
    }

    shard_paths = sorted(
        p for p in tfrecord_dir.glob("*") if p.is_file() and ("train-" in p.name or "val-" in p.name or "test-" in p.name or p.suffix == ".tfrecord")
    )
    if not shard_paths:
        raise FileNotFoundError(f"No TFRecord shards found in {tfrecord_dir}")

    tce_ids: list[str] = []
    kepids: list[int] = []
    labels: list[int] = []
    raw_classes: list[str] = []
    splits: list[str] = []
    rand_splits: list[str] = []
    global_views: list[np.ndarray] = []
    local_views: list[np.ndarray] = []

    seen: set[str] = set()
    skipped_unmatched = 0

    for shard in shard_paths:
        for ex in iter_tfrecord(shard):
            kepid = int(ex["kepid"][0])
            plnt = int(ex["tce_plnt_num"][0])
            tce_id = f"{kepid}_{plnt:02d}"
            if tce_id in seen or tce_id not in split_lookup:
                skipped_unmatched += 1
                continue
            seen.add(tce_id)
            split_name, rand_split, label, raw_cls = split_lookup[tce_id]
            tce_ids.append(tce_id)
            kepids.append(kepid)
            labels.append(label)
            raw_classes.append(raw_cls)
            splits.append(split_name)
            rand_splits.append(rand_split)
            global_views.append(np.asarray(ex["global_view"], dtype=np.float32))
            local_views.append(np.asarray(ex["local_view"], dtype=np.float32))

    output_h5.parent.mkdir(parents=True, exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_h5, "w") as hf:
        hf.create_dataset("tce_id", data=np.asarray(tce_ids, dtype=object), dtype=str_dt)
        hf.create_dataset("kepid", data=np.asarray(kepids, dtype=np.int64))
        hf.create_dataset("label", data=np.asarray(labels, dtype=np.int64))
        hf.create_dataset("av_training_set", data=np.asarray(raw_classes, dtype=object), dtype=str_dt)
        hf.create_dataset("split", data=np.asarray(splits, dtype=object), dtype=str_dt)
        hf.create_dataset("random_tce_split", data=np.asarray(rand_splits, dtype=object), dtype=str_dt)
        hf.create_dataset("global_view", data=np.stack(global_views), compression="gzip", compression_opts=4)
        hf.create_dataset("local_view", data=np.stack(local_views), compression="gzip", compression_opts=4)
        hf.attrs["has_multiview"] = False

    stats = {
        "converted_tces": len(tce_ids),
        "skipped_or_unmatched": skipped_unmatched,
        "shards_read": len(shard_paths),
    }
    logger.info("Converted %d TCEs into %s", len(tce_ids), output_h5)
    return stats


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Convert AstroNet DR24 TFRecords to HDF5.")
    parser.add_argument("--tfrecord-dir", required=True, type=Path)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    root = get_project_root()
    stats = convert_tfrecords_to_hdf5(
        tfrecord_dir=args.tfrecord_dir,
        splits_parquet=root / cfg["paths"]["catalog_splits"],
        output_h5=root / cfg["paths"]["astronet_h5"],
    )
    print(stats)


if __name__ == "__main__":
    main()
