"""Verify RAWr Astro exports independently using NumPy and Astropy.

Run with a built executable as the only argument. Everything lives in a new
temporary directory. No real photos, user settings or catalog are required.
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import astropy
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


WIDTH, HEIGHT = 128, 96
Y, X = np.mgrid[:HEIGHT, :WIDTH]


def fixture(folder, i, offset=0, photometric=False):
    data = np.full((HEIGHT, WIDTH), 0.01, np.float32)
    if not photometric:
        data[14, 10] = -0.003
        data[15, 16] = 1.4
        if i in (0, 7):
            data[50, 10] = 0.90
        if i == 6:
            data[50, 11] = 0.0
    for x, y, amplitude in [(55, 27, 0.12 if photometric else 0.24), (91, 64, 0.24)]:
        data += amplitude * np.exp(-((X - x + offset) ** 2 + (Y - y) ** 2) / 4.0)
    head = fits.Header({
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "RADESYS": "ICRS",
        "CUNIT1": "deg", "CUNIT2": "deg",
        "CRPIX1": 64.5 - offset, "CRPIX2": 48.5, "CRVAL1": 359.995, "CRVAL2": 48.,
        "CD1_1": -2/3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 2/3600,
        "ROWORDER": "TOP-DOWN", "FILTER": "Ha", "EXPTIME": 120., "OBJECT": "QA"
    })
    path = folder / f"light {i:03}.fits"
    fits.writeto(path, data, head)
    return path


def setup(inputs, stretch, name, robust=True, roles=None, groups=None, align=False):
    path = inputs[0].parent / f"{name}.rawrastro"
    n = len(inputs)
    contents = {
        "version": 2,
        "files": [[p.name, p.stat().st_size] for p in inputs],
        "recipe": {
            "roles": roles or ["Light"] * n, "groups": groups or [1] * n,
            "stack": {
                "mode": "Deep", "reference": 0, "enabled": [True] * n,
                "first": 0, "last": n - 1, "boundary": "All", "horizon": 0.6,
                "feather": 0.01, "reject": True, "robust": robust, "align": align,
                "trails": {"fade": 0.0, "gap": 0.0}, "strokes": [],
            },
            "settings": {"stretch": stretch}, "ground_ev": 0.0, "sky_ev": 0.0,
            "photometry": {
                "target": [55.5 / WIDTH, 27.5 / HEIGHT],
                "comparison": [91.5 / WIDTH, 64.5 / HEIGHT],
                "radius": 5.0, "saturation": 1.0,
            },
        },
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(contents, file)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def batch(exe, kind, recipe, inputs, expect_failure=False):
    # Reverse the arguments to verify that the saved file order is restored.
    folder = recipe.parent
    before = {p: digest(p) for p in folder.iterdir()}
    result = subprocess.run(
        [exe, "--astro-batch", kind, recipe, *reversed(inputs)],
        capture_output=True, timeout=60, text=True, encoding="utf-8",
    )
    for path, original in before.items():
        assert digest(path) == original, f"Modified existing file {path}"
    created = set(folder.iterdir()) - before.keys()
    if expect_failure:
        assert result.returncode == 1 and not created, (result, created)
        return
    assert result.returncode == 0, (kind, result.returncode, result.stderr[-700:])
    dest = Path(result.stdout.strip())
    assert created == {dest}, (created, dest)
    return dest


def verify(path):
    with fits.open(path) as hdus:
        hdus.verify("exception")
        data = hdus[0].data.copy()
        head = hdus[0].header
    assert np.isfinite(data).all()
    return data, head, WCS(head).celestial


def check_stack(exe, folder):
    inputs = [fixture(folder, i) for i in range(12)]
    a = setup(inputs, 0.0, "zero")
    b = setup(inputs, 0.5, "asinh")
    master = batch(exe, "master", a, inputs)
    second = batch(exe, "master", b, inputs)
    assert master != second and digest(master) == digest(second)
    m, hm, wm = verify(master)
    e, he, we = verify(batch(exe, "edited", b, inputs))
    assert hm["RAWRKIND"] == "MASTER" and he["RAWRKIND"] == "EDITED"
    assert hm["NCOMBINE"] == 12 and hm["FILTER"] == "Ha" and hm["EXPTIME"] == 120
    assert m.shape == e.shape == (HEIGHT, WIDTH)
    samples = [m[14, 10], m[15, 16], m[50, 10], m[50, 11], e[50, 10]]
    np.testing.assert_allclose(samples, [-0.003, 1.4, 0.01, 0.01, 0.07395416], atol=1e-6)
    print("Signed, HDR, high rejection, low rejection and edited samples", *samples)
    origin = verify(inputs[0])[2]
    sky = origin.pixel_to_world_values(X, Y)
    for solution in (wm, we):
        pixels = solution.world_to_pixel_values(*sky)
        np.testing.assert_allclose(pixels, [X, Y], rtol=0, atol=1e-7)
    print("Master and edited coordinates agree at every pixel")
    starless = verify(batch(exe, "starless", b, inputs))[0]
    stars = verify(batch(exe, "stars", b, inputs))[0]
    assert np.max(stars) > 0.01
    error = np.max(np.abs(starless + stars - e))
    assert error < 1e-5, error
    print("Maximum star recomposition error", error)
    batch(exe, "master", a, inputs[:-1], expect_failure=True)


def check_sky(exe, folder):
    panels = [fixture(folder, 20, 0, True), fixture(folder, 21, 24, True)]
    recipe = setup(panels, 0.0, "mosaic", robust=False)
    mos, hdr, wcs = verify(batch(exe, "mosaic", recipe, panels))
    origin = verify(panels[0])[2]
    x, y = wcs.world_to_pixel_values(*origin.pixel_to_world_values(91, 64))
    sy, sx = np.unravel_index(mos.argmax(), mos.shape)
    assert np.hypot(sx - x, sy - y) < 0.8, (x, y, sx, sy)
    assert mos.shape[1] >= 151 and hdr["NCOMBINE"] == 2
    print("Mosaic spanning RA 0 degrees", mos.shape, "predicted peak", x, y, "actual", sx, sy)
    series = [fixture(folder, i, 0, True) for i in (30, 31, 32)]
    photometry = setup(series, 1.0, "mags", robust=False)
    table = batch(exe, "photometry", photometry, series)
    with table.open(encoding="utf-8", newline="") as file:
        mags = [float(row["delta_mag"]) for row in csv.DictReader(file)]
    np.testing.assert_allclose(mags, [2.5 * np.log10(2)] * 3, atol=0.0001)
    print("Differential magnitudes", mags)


def check_nights(exe, folder):
    # The synthetic sensor has a new dust shadow and a different dark pedestal
    # each night. Both groups should recover exactly the same illumination.
    expected = 0.06 + 0.001 * X + 0.0007 * Y
    paths, roles, groups = [], [], []
    for group, center, dark in [(1, 23, 0.012), (2, 91, 0.024)]:
        gain = 1 - 0.4 * np.exp(-((X - center) ** 2 + (Y - 43) ** 2) / 120)
        gain /= gain.mean()
        for role, signal, duration in [
            ("Light", expected * gain + dark, 120.0),
            ("Dark", dark, 120.0),
            ("Flat", 0.45 * gain + 0.009, 1.0),
            ("FlatDark", 0.009, 1.0),
        ]:
            head = fits.Header({
                "FILTER": "Ha", "EXPTIME": duration, "ROWORDER": "TOP-DOWN",
                "DATE-OBS": f"2026-01-0{group}T21:00:00",
            })
            path = folder / f"night{group}-{role}.fits"
            fits.writeto(path, np.full_like(expected, signal, dtype=np.float32), head)
            paths.append(path)
            groups.append(group)
            roles.append(role)
    recipe = setup(paths, 0., "nights", False, roles, groups)
    master, header, _ = verify(batch(exe, "master", recipe, paths))
    assert header["NCOMBINE"] == 2
    np.testing.assert_allclose(master, expected, rtol=0, atol=1e-6)
    print("Maximum calibrated two-night error", np.max(np.abs(master - expected)))
    wrong = folder / "wrong-filter.fits"
    data, header = fits.getdata(paths[2], header=True, memmap=False)
    header["FILTER"] = "OIII"
    fits.writeto(wrong, data, header)
    paths[2] = wrong
    mismatch = setup(paths, 0., "bad-flat", False, roles, groups)
    batch(exe, "master", mismatch, paths, expect_failure=True)


def check_m13(exe, folder):
    """Some Astropy distributions include a 16-bit SkyView image of M13."""
    data_dir = Path(astropy.__file__).parent / "io/fits/hdu/compressed/tests/data"
    source = data_dir / "m13.fits"
    if not source.is_file():
        print("Skipping M13. This Astropy installation omits the survey fixture.")
        return
    reference = folder / "M13.fits"
    shutil.copyfile(source, reference)
    original = fits.getdata(reference, memmap=False)
    truth = original[::-1].astype(float) / 65535.0
    recipe = setup([reference], 0, "single", robust=False)
    data, header, _ = verify(batch(exe, "master", recipe, [reference]))
    np.testing.assert_allclose(data, truth, atol=1e-7, rtol=0)
    # The fixture specifies EQUINOX and CDELT. Do not copy it as ICRS CD.
    assert "CTYPE1" not in header
    print("M13 single-image maximum error", np.max(np.abs(data - truth)))
    inputs = [reference]
    for i, shift in enumerate([(5, -3), (-7, 1), (3, 4), (-4, -6)]):
        shifted = folder / f"shift{i}.fits"
        fits.writeto(shifted, np.roll(original, shift, axis=(0, 1)))
        inputs.append(shifted)
    recipe = setup(inputs, 0, "translated", align=True)
    data, header, _ = verify(batch(exe, "master", recipe, inputs))
    # Ignore the wrapped edges of the artificial translations.
    errors = np.abs(truth - data)[10:-10, 10:-10]
    assert header["NCOMBINE"] == 5 and np.percentile(errors, 99) < 0.001
    print("M13 with four artificial translations, median and p99 errors", np.percentile(errors, [50, 99]))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        sys.exit("Run python tools/astro_interop.py <path-to-rawr> with assertions enabled")
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="rawr-astro-") as directory:
        for check in (check_stack, check_sky, check_nights, check_m13):
            check(binary, Path(directory).resolve())
    print("All checks passed. Inputs and previous outputs were unchanged.")
