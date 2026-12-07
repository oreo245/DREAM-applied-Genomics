"""Strict DREAM image/FASTA validation and atomic, traversal-safe data I/O."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import numpy as np
from PIL import Image

CANONICAL = frozenset('ACDEFGHIKLMNPQRSTVWY')
CHANNELS = ('microtubules', 'nucleus', 'er')

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as out:
            json.dump(value, out, indent=2, sort_keys=True, allow_nan=False); out.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_jsonl(path, records):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as out:
            for record in records: out.write(json.dumps(record, sort_keys=True, allow_nan=False)+'\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]

def read_fasta(path, max_length=None):
    records = []; header = None; chunks = []
    with open(path) as stream:
        for raw in stream:
            line = raw.strip()
            if not line: continue
            if line.startswith('>'):
                if header is not None: records.append((header, ''.join(chunks)))
                header, chunks = line[1:], []
            elif header is None: raise ValueError('Sequence before FASTA header')
            else: chunks.append(line)
    if header is not None: records.append((header, ''.join(chunks)))
    if len(records) != 1: raise ValueError(f'Expected one supplied FASTA record, found {len(records)}')
    header, seq = records[0]
    if not seq: raise ValueError('Empty supplied sequence')
    if set(seq) - CANONICAL: raise ValueError(f'Unsupported residues: {sorted(set(seq)-CANONICAL)}')
    if max_length is not None and len(seq)>max_length: raise ValueError(f'Length {len(seq)} exceeds {max_length}; no truncation')
    return header, seq

def sequence_hash(seq): return hashlib.sha256(seq.encode('ascii')).hexdigest()

def load_image(path, shape=(512, 512)):
    path = Path(path)
    if path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        arr = tifffile.imread(path)
        if arr.dtype != np.float32: raise ValueError(f'{path.name}: TIFF must be float32, got {arr.dtype}')
    else:
        arr = np.array(Image.open(path))
        if arr.dtype != np.uint8: raise ValueError(f'{path.name}: PNG must be uint8, got {arr.dtype}')
        arr = arr.astype(np.float32) / 255.0
    if arr.shape != shape or not np.isfinite(arr).all(): raise ValueError(f'{path.name}: invalid shape or nonfinite image')
    return arr

def prediction_input(record):
    """Project training records to the exact organizer-style inference fields."""
    return {'prediction_id': record['sample_id'],
            'microtubules_image': record['microtubules_path'],
            'nucleus_image': record['nucleus_path'], 'er_image': record['er_path'],
            'fasta_file': record['fasta_path'],
            **({'mask_image': record['optional_mask_path']} if record.get('optional_mask_path') else {})}

def write_prediction(path, image):
    import tifffile
    image = np.asarray(image)
    if image.shape != (512, 512) or image.dtype != np.float32 or not np.isfinite(image).all():
        raise ValueError('Prediction must be a finite512x512 float32 array')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+'.', suffix='.tiff', dir=path.parent)
    os.close(fd)
    try:
        tifffile.imwrite(tmp, image)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def safe_extract_selected(archive, destination, selected):
    """Reject unsafe archive headers, then atomically extract only named regular files."""
    destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
    selected = set(selected); found = set(); seen = set()
    with tarfile.open(archive, 'r:*') as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or '\\' in member.name:
                raise ValueError(f'Unsafe TAR path {member.name!r}')
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f'Unsafe TAR member {member.name!r}')
            if member.name in seen: raise ValueError(f'Duplicate TAR member {member.name!r}')
            seen.add(member.name)
            if member.name not in selected: continue
            if not member.isfile(): raise ValueError('Selected entry is not a regular file')
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination): raise ValueError('Extraction escapes destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=target.name+'.', dir=target.parent)
            try:
                with os.fdopen(fd, 'wb') as out, tar.extractfile(member) as src:
                    for block in iter(lambda: src.read(1024*1024), b''): out.write(block)
                os.replace(tmp, target)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
            found.add(member.name)
    if found != selected: raise ValueError(f'Missing archive members: {sorted(selected-found)}')
