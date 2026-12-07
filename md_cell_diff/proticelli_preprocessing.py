"""Fixed DREAM-to-ProtiCelli spatial/range contract, without target fitting.

Sources: pinned participant docs/data.md (KOLF 0.0941867 um/px),
ProtiCelli data/preprocessing.py and _training.py at a3575c6. Native decoding
is model._decode_latents: clamp to [0,1.3], then average RGB. This module
never uses the visualization export or rescales by a prediction/target maximum.
Resampling reverses coordinates, not the information lost by interpolation.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

DREAM_UM_PER_PX = 0.0941867
PROTICELLI_UM_PER_PX = 0.1067
REFERENCE_CHANNELS = ('microtubules', 'nucleus', 'er')

@dataclass(frozen=True)
class SpatialTransform:
    source_hw: tuple[int, int] = (512, 512)
    source_um_per_px: float = DREAM_UM_PER_PX
    native_um_per_px: float = PROTICELLI_UM_PER_PX
    native_hw: tuple[int, int] = (512, 512)
    provenance: str = 'participant/docs/data.md:KOLF2.1J=0.0941867um/px;ProtiCelli/data/preprocessing.py=0.1067um/px'

    def __post_init__(self):
        if (len(self.source_hw) != 2 or len(self.native_hw) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (*self.source_hw, *self.native_hw))):
            raise ValueError('Spatial shapes must be two positive integers')
        if not np.isfinite([self.source_um_per_px, self.native_um_per_px]).all() or min(self.source_um_per_px, self.native_um_per_px) <= 0:
            raise ValueError('Documented finite positive pixel sizes required')
        if min(self.resampled_hw) < 1:
            raise ValueError('Empty physical resampling')
        if any(a > b for a, b in zip(self.resampled_hw, self.native_hw)):
            raise ValueError('Native field would crop source coverage; tiling/other mapping must be separately qualified')
        if not self.provenance:
            raise ValueError('Physical-scale provenance required')

    @property
    def resampled_hw(self):
        ratio = self.source_um_per_px / self.native_um_per_px
        return tuple(round(v * ratio) for v in self.source_hw)

    @property
    def padding_tblr(self):
        rh, rw = self.resampled_hw
        dh, dw = self.native_hw[0] - rh, self.native_hw[1] - rw
        return dh // 2, dh - dh // 2, dw // 2, dw - dw // 2

    def to_dict(self):
        value = asdict(self)
        value.update(resampled_hw=list(self.resampled_hw), padding_tblr=list(self.padding_tblr),
            channel_order=list(REFERENCE_CHANNELS), interpolation='skimage.resize order=1 mode=reflect anti_aliasing=downsample',
            full_original_grid_covered=True, inverse_is_lossless=False)
        return value

    @classmethod
    def from_dict(cls, value):
        obj = cls(source_hw=tuple(value['source_hw']), source_um_per_px=float(value['source_um_per_px']),
            native_um_per_px=float(value['native_um_per_px']), native_hw=tuple(value['native_hw']), provenance=value['provenance'])
        if 'resampled_hw' in value and tuple(value['resampled_hw']) != obj.resampled_hw:
            raise ValueError('Serialized resampling shape changed')
        if 'padding_tblr' in value and tuple(value['padding_tblr']) != obj.padding_tblr:
            raise ValueError('Serialized padding changed')
        return obj

    def source_xy_to_native(self, xy):
        """Pixel-center coordinates; reflects actual integer resized shape."""
        p = np.asarray(xy, dtype=np.float64)
        rh, rw = self.resampled_hw; top, _, left, _ = self.padding_tblr
        return (p + .5) * np.array([rw / self.source_hw[1], rh / self.source_hw[0]]) + np.array([left, top]) - .5

    def native_xy_to_source(self, xy):
        p = np.asarray(xy, dtype=np.float64)
        rh, rw = self.resampled_hw; top, _, left, _ = self.padding_tblr
        return (p + .5 - np.array([left, top])) / np.array([rw / self.source_hw[1], rh / self.source_hw[0]]) - .5


def _unit_channel(value, shape):
    if isinstance(value, (str, Path)):
        from .data import load_image
        array = load_image(value, shape=shape)
    else:
        array = np.asarray(value)
        if array.dtype == np.uint8:
            array = array.astype(np.float32) / 255.
        elif array.dtype.kind == 'f':
            array = array.astype(np.float32)
        else:
            raise ValueError('Explicit uint8 counts or unit-range float32 required')
    if array.shape != shape or not np.isfinite(array).all() or np.min(array) < 0 or np.max(array) > 1:
        raise ValueError('DREAM channel must be finite and unit-range on the original grid')
    return np.asarray(array, dtype=np.float32)


def _resize_chw(array, shape, *, nearest=False):
    from skimage.transform import resize
    x = np.asarray(array, dtype=np.float32)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError('Finite CHW array required')
    if x.shape[-2:] == tuple(shape):
        return x.copy()
    return np.stack([resize(channel, shape, order=0 if nearest else 1, mode='reflect',
        anti_aliasing=False if nearest else any(a > b for a, b in zip(x.shape[-2:], shape)),
        preserve_range=True).astype(np.float32) for channel in x])


def _to_native(array, spatial, *, mask=False):
    if tuple(array.shape[-2:]) != spatial.source_hw:
        raise ValueError('Source shape differs from spatial lock')
    resized = _resize_chw(array, spatial.resampled_hw, nearest=mask)
    top, bottom, left, right = spatial.padding_tblr
    return np.pad(resized, ((0, 0), (top, bottom), (left, right)), mode='constant', constant_values=0 if mask else -1).astype(np.float32)


def references_to_native(record, spatial=None):
    """Read only reference fields; even a supplied target key is never consulted."""
    spatial = spatial or SpatialTransform()
    stack = np.stack([_unit_channel(record[name + '_path'], spatial.source_hw) for name in REFERENCE_CHANNELS])
    return _to_native(stack * 2 - 1, spatial), spatial


def target_to_native(record, spatial):
    """TRAIN/VAL-only explicit target loading, separated from inference inputs."""
    target = _unit_channel(record['target_path'], spatial.source_hw)
    return _to_native(target[None] * 2 - 1, spatial)


def mask_to_native(record, spatial):
    path = record.get('optional_mask_path')
    if not path:
        return None
    from PIL import Image
    a = np.asarray(Image.open(path))
    if a.shape != spatial.source_hw:
        raise ValueError('Mask spatial grid mismatch')
    return _to_native((a > 0)[None].astype(np.float32), spatial, mask=True)


def prediction_to_dream(prediction, spatial):
    """Undo center padding and resample to the complete original DREAM grid.

    Accepts the native float32 decode (nominal [0,1.3]); no target-dependent
    gain, max normalization, intensity clipping or 8-bit export is performed.
    """
    a = np.asarray(prediction, dtype=np.float32)
    if a.shape == (1, *spatial.native_hw):
        a = a[0]
    if a.shape != spatial.native_hw or not np.isfinite(a).all():
        raise ValueError('Finite native-grid grayscale prediction required')
    top, _, left, _ = spatial.padding_tblr; rh, rw = spatial.resampled_hw
    return _resize_chw(a[None, top:top + rh, left:left + rw], spatial.source_hw)[0].astype(np.float32)


def apply_shared_d4(references, target, mask=None, *, index):
    """One uniformly chosen D4 index shared across channels before VAE encoding."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < 8:
        raise ValueError('D4 index must be 0..7')
    spatial = np.asarray(references).shape[-2:]
    if len(spatial) != 2 or spatial[0] != spatial[1]:
        raise ValueError('D4 requires square images')
    def one(a):
        if a is None: return None
        if tuple(np.asarray(a).shape[-2:]) != tuple(spatial):
            raise ValueError('All D4 channels must share a spatial grid')
        result = np.rot90(np.asarray(a), k=int(index) % 4, axes=(-2, -1))
        if int(index) >= 4: result = np.flip(result, axis=-1)
        return result.copy()
    return one(references), one(target), one(mask)
