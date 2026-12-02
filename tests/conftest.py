"""Shared GPU, offscreen viewer and headless Qt fixtures."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any

import pytest
import wgpu
from rendercanvas.offscreen import RenderCanvas
from swiftsimio import SWIFTDataset

from stuccoer import visualize
from stuccoer.gpu import SPH_COMPUTE_FEATURE
from stuccoer.viewer import ParticleView


@pytest.fixture(scope="session")
def gpu_device() -> wgpu.GPUDevice:
    """
    Configure the shared device before the first viewer is created.

    Returns
    -------
    wgpu.GPUDevice
        Device with optional FP32 blending and atomics enabled when supported.
    """
    adapters = wgpu.gpu.enumerate_adapters_sync()
    if not adapters:
        pytest.skip("No WebGPU adapter")
    adapter = next(
        (adapter for adapter in adapters if "float32-blendable" in adapter.features),
        adapters[0],
    )
    wgpu.preconfigure_default_device(
        "stuccoer-tests",
        adapter=adapter,
        preferred_features={"float32-blendable", SPH_COMPUTE_FEATURE},
    )
    return wgpu.get_default_device()


@pytest.fixture(scope="session")
def sph_device(gpu_device: wgpu.GPUDevice) -> None:
    """
    Require the optional GPU feature used by SPH.

    Parameters
    ----------
    gpu_device : wgpu.GPUDevice
        Device configured for the viewer tests.
    """
    if "float32-blendable" not in gpu_device.features:
        pytest.skip("No WebGPU adapter with float32-blendable")


@pytest.fixture
def offscreen_view(gpu_device: wgpu.GPUDevice) -> Iterator[Callable[..., ParticleView]]:
    """
    Open offscreen viewers and close them after each test.

    Parameters
    ----------
    gpu_device : wgpu.GPUDevice
        Device configured before the first viewer is created.

    Yields
    ------
    Callable[..., ParticleView]
        Factory accepting a dataset and visualization options.
    """
    with ExitStack() as stack:

        def open_view(source: SWIFTDataset, **options: Any) -> ParticleView:
            """
            Create a 128 by 96 offscreen viewer at full render resolution.

            Parameters
            ----------
            source : SWIFTDataset
                Dataset to display.
            **options : object
                Optional overrides for the visualization settings.

            Returns
            -------
            ParticleView
                Viewer owned by the test fixture.
            """
            view = visualize(
                source,
                canvas=RenderCanvas(size=(128, 96)),
                start_loop=False,
                grid=False,
                render_scale=1,
                **options,
            )
            stack.callback(view.close)
            return view

        yield open_view


@pytest.fixture
def headless_qt(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Select Qt's offscreen platform for native window tests.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture controlling the Qt platform environment setting.
    """
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
