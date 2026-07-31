"""`run_case` writes one channel-stacked volume per case, resampling each modality
by its own spacing.

Two regressions are pinned here, both fixed in 77d3a89 and neither previously
executed — the multi-modality path had no coverage at all, and the no-mask path
was provably unreachable.

1. Output layout. `run_case` used to write one single-channel file per modality,
   `{img_id}_000{mod_id}.b2nd`. `SurvivalData.__getitem__` loads exactly one file,
   `{case_id}.b2nd`, and has no way to discover or stack per-modality files, so
   anything beyond one modality was unreachable through preprocessing. Note that a
   single-modality run cannot detect this: with C=1 a correct stack and a broken
   one are indistinguishable, which is why these tests use four modalities.

2. Spacing. `original_spacing` was bound only inside `if has_mask:`, from the
   *mask*. That made the no-mask branch raise `UnboundLocalError` before reaching
   its own resampling code, and it silently resampled every modality as though it
   shared modality 0's spacing.

Synthetic SimpleITK volumes, no real data needed. Each modality carries a bright
blob at its own location so channels stay individually identifiable through
resampling, cropping and normalization.
"""

import numpy as np
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("batchgenerators")
pytest.importorskip("nnunetv2")

import SimpleITK as sitk  # noqa: E402

from medsurvival3d.data.preprocessing.datasets.template_brain_preprocessing import (  # noqa: E402
    run_case,
)
from medsurvival3d.utils.io import Blosc2IO  # noqa: E402

VOLUME = (64, 64, 64)
CROP = (32, 32, 32)
TARGET_SPACING = (1.0, 1.0, 1.0)
NUM_MODALITIES = 4
CENTRE = tuple(v // 2 for v in VOLUME)
MASK_HALF_WIDTH = 12
BLOB_HALF_WIDTH = 3
BLOB_VALUE = 20.0

# Distinct per modality, and inside the crop window so they survive it. Offsets are
# in (z, y, x) — the axis order SimpleITK hands back from GetArrayFromImage.
BLOB_OFFSETS = [(-8, 0, 0), (8, 0, 0), (0, -8, 0), (0, 8, 0)]


def _blob_centre(mod_id):
    return tuple(c + o for c, o in zip(CENTRE, BLOB_OFFSETS[mod_id]))


def _planted_offset(mod_id):
    """Modality `mod_id`'s blob position relative to modality 0's, in voxels.

    Assertions use offsets between channels rather than absolute positions, so they
    do not depend on where `get_mask_center` puts the crop origin. Re-deriving that
    here would only test a copy of the production arithmetic.
    """
    return tuple(o - z for o, z in zip(BLOB_OFFSETS[mod_id], BLOB_OFFSETS[0]))


def _cube(array, centre, half_width, value):
    slicer = tuple(slice(c - half_width, c + half_width) for c in centre)
    array[slicer] = value
    return array


def _write_nifti(path, array, spacing_zyx):
    """`spacing_zyx` is in numpy axis order; SimpleITK wants it reversed."""
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.SetSpacing(tuple(float(s) for s in spacing_zyx[::-1]))
    sitk.WriteImage(image, str(path))


def _modality_volume(mod_id, shape=VOLUME, centre=None):
    rng = np.random.default_rng(mod_id)
    array = rng.normal(size=shape).astype(np.float32)
    return _cube(array, centre or _blob_centre(mod_id), BLOB_HALF_WIDTH, BLOB_VALUE)


def _mask_volume():
    array = np.zeros(VOLUME, dtype=np.float32)
    return _cube(array, CENTRE, MASK_HALF_WIDTH, 1.0)


@pytest.fixture
def case(tmp_path):
    """A four-modality case with a brain mask, staged nnU-Net style."""
    images = tmp_path / "imagesTr"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()

    for mod_id in range(NUM_MODALITIES):
        _write_nifti(
            images / f"case001_000{mod_id}.nii.gz", _modality_volume(mod_id), TARGET_SPACING
        )
    _write_nifti(masks / "case001_0000_bet.nii.gz", _mask_volume(), TARGET_SPACING)

    return tmp_path


def _preprocess(base_path, out_dir, img_id="case001", num_modalities=NUM_MODALITIES):
    out_dir.mkdir(exist_ok=True)
    run_case(
        base_path=str(base_path),
        img_id=img_id,
        target_spacing=TARGET_SPACING,
        crop_size=CROP,
        output_dir=str(out_dir),
        num_modalities=num_modalities,
        brain_extract=False,
    )
    return out_dir


def _load(path):
    array, _ = Blosc2IO.load(str(path), mode="r")
    return np.asarray(array[...])


def test_writes_exactly_one_file_per_case(case, tmp_path):
    out_dir = _preprocess(case, tmp_path / "prep")

    assert sorted(p.name for p in out_dir.glob("*.b2nd")) == ["case001.b2nd"]


def test_output_stacks_every_modality_into_one_volume(case, tmp_path):
    out_dir = _preprocess(case, tmp_path / "prep")

    assert _load(out_dir / "case001.b2nd").shape == (NUM_MODALITIES, *CROP)


def _blob_offsets_from_channel_zero(volume):
    peaks = [np.unravel_index(np.argmax(volume[c]), CROP) for c in range(volume.shape[0])]
    return [tuple(int(p - z) for p, z in zip(peak, peaks[0])) for peak in peaks]


def test_channels_stay_in_modality_order(case, tmp_path):
    """Channel c must hold modality c, not a repeat of one modality."""
    out_dir = _preprocess(case, tmp_path / "prep")
    volume = _load(out_dir / "case001.b2nd")

    found = _blob_offsets_from_channel_zero(volume)

    assert found == [_planted_offset(c) for c in range(NUM_MODALITIES)]


def test_case_without_a_mask_is_preprocessed(tmp_path):
    """The no-mask branch used to raise UnboundLocalError before it could run."""
    images = tmp_path / "imagesTr"
    images.mkdir()
    for mod_id in range(NUM_MODALITIES):
        _write_nifti(
            images / f"case001_000{mod_id}.nii.gz", _modality_volume(mod_id), TARGET_SPACING
        )

    out_dir = _preprocess(tmp_path, tmp_path / "prep")

    assert _load(out_dir / "case001.b2nd").shape == (NUM_MODALITIES, *CROP)


def test_each_modality_is_resampled_by_its_own_spacing(tmp_path):
    """Modality 1 is acquired at 2 mm; resampling it as though it were 1 mm — the
    mask's spacing — halves its physical extent and displaces its blob."""
    images = tmp_path / "imagesTr"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()

    coarse_spacing = (2.0, 2.0, 2.0)
    coarse_shape = tuple(v // 2 for v in VOLUME)
    coarse_centre = tuple(c // 2 for c in _blob_centre(1))

    for mod_id in range(NUM_MODALITIES):
        if mod_id == 1:
            _write_nifti(
                images / f"case001_000{mod_id}.nii.gz",
                _modality_volume(mod_id, shape=coarse_shape, centre=coarse_centre),
                coarse_spacing,
            )
        else:
            _write_nifti(
                images / f"case001_000{mod_id}.nii.gz",
                _modality_volume(mod_id),
                TARGET_SPACING,
            )
    _write_nifti(masks / "case001_0000_bet.nii.gz", _mask_volume(), TARGET_SPACING)

    out_dir = _preprocess(tmp_path, tmp_path / "prep")
    volume = _load(out_dir / "case001.b2nd")

    found = _blob_offsets_from_channel_zero(volume)[1]

    # Resampling 2 mm -> 1 mm doubles the extent, putting the blob back at the same
    # physical point as its 1 mm twin. Upsampling a cube smears its peak by a voxel
    # or two, hence the tolerance; resampling at the wrong spacing would instead
    # halve the offset, displacing the blob by 8 voxels or pushing it out of the crop.
    drift = max(abs(f - p) for f, p in zip(found, _planted_offset(1)))
    assert drift <= 3, f"blob at offset {found}, expected near {_planted_offset(1)}"
