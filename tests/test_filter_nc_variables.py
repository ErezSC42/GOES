"""
Tests for filter_nc_variables() and the variables= parameter in download().

These tests are fully offline — no network calls are made.  A synthetic
NetCDF4 file modelled on a GOES ABI-L2-MCMIP product (16 CMI bands + DQF
flags + coordinate/metadata variables) is built in a temporary directory
and used throughout.
"""
import os
import numpy as np
import pytest
from netCDF4 import Dataset

import GOES
from GOES.processing.processing_data import filter_nc_variables


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NY, NX = 40, 40
ALL_BANDS = [f'{i:02d}' for i in range(1, 17)]  # '01' … '16'


def _make_mcmip(path):
    """Write a minimal MCMIP-like NetCDF4 file with 16 CMI + 16 DQF bands."""
    ds = Dataset(path, 'w', format='NETCDF4')

    # global attributes (subset of real GOES attributes)
    ds.platform_ID = 'G16'
    ds.processing_level = 'L2'
    ds.title = 'ABI L2 Cloud and Moisture Imagery'

    # dimensions
    ds.createDimension('y', NY)
    ds.createDimension('x', NX)
    ds.createDimension('number_of_time_bounds', 2)

    # coordinate variables
    x = ds.createVariable('x', 'f4', ('x',))
    x.units = 'rad'
    x.long_name = 'GOES fixed grid projection x-coordinate'
    x[:] = np.linspace(-0.1, 0.1, NX, dtype='f4')

    y = ds.createVariable('y', 'f4', ('y',))
    y.units = 'rad'
    y.long_name = 'GOES fixed grid projection y-coordinate'
    y[:] = np.linspace(-0.1, 0.1, NY, dtype='f4')

    t = ds.createVariable('t', 'f8', ())
    t.units = 'seconds since 2000-01-01 12:00:00'
    t.long_name = 'time'
    t[:] = 1.0

    tb = ds.createVariable('time_bounds', 'f8', ('number_of_time_bounds',))
    tb[:] = [0.5, 1.5]

    proj = ds.createVariable('goes_imager_projection', 'i4', ())
    proj.perspective_point_height = 35786023.0
    proj.longitude_of_projection_origin = -75.0
    proj.sweep_angle_axis = 'x'
    proj[:] = -2147483647

    # 16 CMI + DQF image bands
    rng = np.random.default_rng(42)
    for band in ALL_BANDS:
        cmi = ds.createVariable(f'CMI_C{band}', 'f4', ('y', 'x'))
        cmi.long_name = f'CMI band {band}'
        cmi.standard_name = f'toa_brightness_temperature'
        cmi.units = 'K'
        cmi[:] = rng.uniform(200, 300, (NY, NX)).astype('f4')

        dqf = ds.createVariable(f'DQF_C{band}', 'i1', ('y', 'x'))
        dqf.long_name = f'DQF band {band}'
        dqf[:] = np.zeros((NY, NX), dtype='i1')

    ds.close()


def _make_single_band(path):
    """Write a minimal single-band CMIP-like file (variable name 'CMI')."""
    ds = Dataset(path, 'w', format='NETCDF4')
    ds.platform_ID = 'G16'
    ds.processing_level = 'L2'
    ds.createDimension('y', NY)
    ds.createDimension('x', NX)

    x = ds.createVariable('x', 'f4', ('x',))
    x[:] = np.linspace(-0.1, 0.1, NX, dtype='f4')
    y = ds.createVariable('y', 'f4', ('y',))
    y[:] = np.linspace(-0.1, 0.1, NY, dtype='f4')

    cmi = ds.createVariable('CMI', 'f4', ('y', 'x'))
    cmi.long_name = 'CMI'
    cmi.units = 'K'
    cmi[:] = np.full((NY, NX), 250.0, dtype='f4')

    dqf = ds.createVariable('DQF', 'i1', ('y', 'x'))
    dqf[:] = np.zeros((NY, NX), dtype='i1')

    ds.close()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mcmip_file(tmp_path):
    p = tmp_path / 'mcmip.nc'
    _make_mcmip(str(p))
    return str(p)


@pytest.fixture()
def single_band_file(tmp_path):
    p = tmp_path / 'cmip.nc'
    _make_single_band(str(p))
    return str(p)


@pytest.fixture()
def dst(tmp_path):
    return str(tmp_path / 'out.nc')


# ---------------------------------------------------------------------------
# filter_nc_variables — core behaviour
# ---------------------------------------------------------------------------

class TestFilterNcVariables:

    def test_requested_bands_present(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C08', 'CMI_C13'])
        with Dataset(dst) as ds:
            assert 'CMI_C08' in ds.variables
            assert 'CMI_C13' in ds.variables

    def test_paired_dqf_auto_included(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C08', 'CMI_C13'])
        with Dataset(dst) as ds:
            assert 'DQF_C08' in ds.variables
            assert 'DQF_C13' in ds.variables

    def test_unrequested_bands_excluded(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            excluded = [b for b in ALL_BANDS if b != '13']
            for band in excluded:
                assert f'CMI_C{band}' not in ds.variables
                assert f'DQF_C{band}' not in ds.variables

    def test_metadata_variables_preserved(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            for var in ('x', 'y', 't', 'time_bounds', 'goes_imager_projection'):
                assert var in ds.variables, f'{var} missing from filtered file'

    def test_global_attributes_preserved(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            assert ds.platform_ID == 'G16'
            assert ds.processing_level == 'L2'
            assert ds.title == 'ABI L2 Cloud and Moisture Imagery'

    def test_dimensions_preserved(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            assert ds.dimensions['y'].size == NY
            assert ds.dimensions['x'].size == NX

    def test_data_values_unchanged(self, mcmip_file, dst):
        with Dataset(mcmip_file) as src:
            original = src.variables['CMI_C13'][:].copy()
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            np.testing.assert_array_almost_equal(ds.variables['CMI_C13'][:], original)

    def test_variable_attributes_preserved(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        with Dataset(dst) as ds:
            assert ds.variables['CMI_C13'].long_name == 'CMI band 13'
            assert ds.variables['CMI_C13'].units == 'K'

    def test_output_is_smaller_than_source(self, mcmip_file, dst):
        filter_nc_variables(mcmip_file, dst, ['CMI_C08'])
        assert os.path.getsize(dst) < os.path.getsize(mcmip_file)

    def test_single_band_file_passthrough(self, single_band_file, dst):
        """Filtering a file that has only one image variable keeps it intact."""
        filter_nc_variables(single_band_file, dst, ['CMI'])
        with Dataset(dst) as ds:
            assert 'CMI' in ds.variables
            assert 'DQF' in ds.variables

    def test_multiple_bands_all_kept(self, mcmip_file, dst):
        wanted = ['CMI_C01', 'CMI_C07', 'CMI_C13', 'CMI_C16']
        filter_nc_variables(mcmip_file, dst, wanted)
        with Dataset(dst) as ds:
            for v in wanted:
                assert v in ds.variables
            # bands not in wanted list should be absent
            for band in ALL_BANDS:
                if f'CMI_C{band}' not in wanted:
                    assert f'CMI_C{band}' not in ds.variables

    def test_output_compatible_with_open_dataset(self, mcmip_file, dst):
        """Filtered file must be openable and readable via open_dataset."""
        filter_nc_variables(mcmip_file, dst, ['CMI_C13'])
        od = GOES.open_dataset(dst)
        assert od is not None
        field, lons, lats = od.image('CMI_C13', lonlat=None)
        assert field is not None
        assert field.data.shape == (NY, NX)


# ---------------------------------------------------------------------------
# download() variables= integration (offline: monkeypatching download_file)
# ---------------------------------------------------------------------------

class TestDownloadVariablesParam:

    def test_variables_triggers_filtering(self, tmp_path, monkeypatch, mcmip_file):
        """download() with variables= must produce a filtered file."""

        # Intercept download_file so it copies our synthetic file instead of
        # hitting the network.
        import GOES.downloads.download_data as dl_mod

        def fake_download_file(url, name_file, path_out, **kwargs):
            import shutil
            shutil.copy(mcmip_file, path_out + name_file)

        monkeypatch.setattr(dl_mod, 'download_file', fake_download_file)

        # Also stub s3fs so listing works without a network.
        filename = 'OR_ABI-L2-MCMIPF-M6_G16_s20231520000000_e20231520009000_c20231520009100.nc'

        class FakeS3:
            def ls(self, path):
                return [f'noaa-goes16/ABI-L2-MCMIPF/2023/152/00/{filename}']

        monkeypatch.setattr(dl_mod.s3fs, 'S3FileSystem', lambda **kw: FakeS3())

        out_dir = str(tmp_path) + '/'
        result = dl_mod.download(
            Satellite='goes16',
            Product='ABI-L2-MCMIPF',
            DateTimeIni='20230601-000000',
            DateTimeFin='20230601-000900',
            path_out=out_dir,
            variables=['CMI_C08', 'CMI_C13'],
            show_download_progress=False,
        )

        assert len(result) == 1
        out_path = result[0]
        assert os.path.isfile(out_path)

        with Dataset(out_path) as ds:
            assert 'CMI_C08' in ds.variables
            assert 'CMI_C13' in ds.variables
            assert 'DQF_C08' in ds.variables
            assert 'DQF_C13' in ds.variables
            # other bands must be gone
            for band in ALL_BANDS:
                if band not in ('08', '13'):
                    assert f'CMI_C{band}' not in ds.variables

    def test_no_variables_leaves_file_intact(self, tmp_path, monkeypatch, mcmip_file):
        """download() without variables= must save the file unchanged."""

        import GOES.downloads.download_data as dl_mod

        def fake_download_file(url, name_file, path_out, **kwargs):
            import shutil
            shutil.copy(mcmip_file, path_out + name_file)

        monkeypatch.setattr(dl_mod, 'download_file', fake_download_file)

        filename = 'OR_ABI-L2-MCMIPF-M6_G16_s20231520000000_e20231520009000_c20231520009100.nc'

        class FakeS3:
            def ls(self, path):
                return [f'noaa-goes16/ABI-L2-MCMIPF/2023/152/00/{filename}']

        monkeypatch.setattr(dl_mod.s3fs, 'S3FileSystem', lambda **kw: FakeS3())

        out_dir = str(tmp_path) + '/'
        result = dl_mod.download(
            Satellite='goes16',
            Product='ABI-L2-MCMIPF',
            DateTimeIni='20230601-000000',
            DateTimeFin='20230601-000900',
            path_out=out_dir,
            show_download_progress=False,
        )

        assert len(result) == 1
        with Dataset(result[0]) as ds:
            # all 16 bands must be present
            for band in ALL_BANDS:
                assert f'CMI_C{band}' in ds.variables
