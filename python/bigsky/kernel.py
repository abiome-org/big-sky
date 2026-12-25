"""Zero-copy Python bindings for the BigSky Blood Simulation Kernel (`libbigsky.so`).

Provides:
- ``BigSkySession``: resident in-process simulation session with O(1) counterfactual
  ``fork()``, coupled physics ``step()``, JSON ``mutate()``, 475-asset C++20
  ``spawn_sierra_asset()``, zero-copy NumPy/PyTorch multispectral + thermal ``render()``,
  ``save_png()``, structured ``critique()``, and ``state()``.
- ``BigSkyRlPool``: vectorized `@derive(std.SoA)` multi-domain RL pool with zero-copy
  NumPy ``step()`` and O(1) per-env ``fork_env()``.
"""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "COLOR_AGX",
    "COLOR_MAXAR",
    "COLOR_MAXAR_PAN",
    "COLOR_NATURAL",
    "DOMAIN_BASIN_GEO",
    "DOMAIN_FLIGHT",
    "DOMAIN_ORBITAL",
    "DOMAIN_RACING",
    "LENS_BROWN_CONRADY",
    "LENS_FISHEYE_EQUIDISTANT",
    "LENS_FISHEYE_KANNALA",
    "LENS_ORTHO",
    "LENS_PINHOLE",
    "PNG_CHANNEL_CIR",
    "PNG_CHANNEL_DEPTH",
    "PNG_CHANNEL_LWIR",
    "PNG_CHANNEL_NDVI",
    "PNG_CHANNEL_RGB",
    "PNG_CHANNEL_SEMANTIC",
    "PNG_CHANNEL_SWIR",
    "RL_ACT_DIM",
    "RL_OBS_DIM",
    "SHUTTER_GLOBAL",
    "SHUTTER_PUSHBROOM_TDI",
    "SHUTTER_ROLLING_CMOS",
    "BigSkyKernelError",
    "BigSkyRlPool",
    "BigSkySession",
    "CameraSpec",
    "CritiqueReport",
    "RenderResult",
    "gpu_available",
    "kernel_version",
    "load_library",
    "sierra_asset_count",
]

DOMAIN_ORBITAL = 0
DOMAIN_FLIGHT = 1
DOMAIN_RACING = 2
DOMAIN_BASIN_GEO = 3

_DOMAIN_BY_NAME: dict[str, int] = {
    "orbital": DOMAIN_ORBITAL,
    "leo": DOMAIN_ORBITAL,
    "flight": DOMAIN_FLIGHT,
    "air": DOMAIN_FLIGHT,
    "racing": DOMAIN_RACING,
    "race": DOMAIN_RACING,
    "basin": DOMAIN_BASIN_GEO,
    "basin_geo": DOMAIN_BASIN_GEO,
}

LENS_PINHOLE = 0
LENS_ORTHO = 1
LENS_BROWN_CONRADY = 2
LENS_FISHEYE_EQUIDISTANT = 3
LENS_FISHEYE_KANNALA = 4

SHUTTER_GLOBAL = 0
SHUTTER_ROLLING_CMOS = 1
SHUTTER_PUSHBROOM_TDI = 2

COLOR_NATURAL = 0
COLOR_MAXAR = 1
COLOR_MAXAR_PAN = 2
COLOR_AGX = 3

PNG_CHANNEL_RGB = 0
PNG_CHANNEL_CIR = 1
PNG_CHANNEL_LWIR = 2
PNG_CHANNEL_NDVI = 3
PNG_CHANNEL_SWIR = 4
PNG_CHANNEL_SEMANTIC = 5
PNG_CHANNEL_DEPTH = 6

RL_OBS_DIM = 8
RL_ACT_DIM = 4


class BigSkyKernelError(RuntimeError):
    """Error raised when a native `libbigsky.so` C-ABI call fails."""


@dataclass(frozen=True)
class CameraSpec:
    """Optics v2 camera parameters packed into the 12-double C-ABI descriptor."""

    pos_enu: tuple[float, float, float] = (-600.0, -680.0, 420.0)
    look_at_enu: tuple[float, float, float] = (0.0, 0.0, 30.0)
    vfov_deg: float = 46.0
    ortho_gsd_m: float = 0.0
    altitude_asl_m: float = -1.0
    lens_model: int = LENS_PINHOLE
    shutter_mode: int = SHUTTER_GLOBAL
    exposure_s: float = 0.0

    def to_array(self) -> np.ndarray:
        alt = self.altitude_asl_m if self.altitude_asl_m > 0.0 else max(0.0, float(self.pos_enu[2]))
        return np.array(
            [
                float(self.pos_enu[0]),
                float(self.pos_enu[1]),
                float(self.pos_enu[2]),
                float(self.look_at_enu[0]),
                float(self.look_at_enu[1]),
                float(self.look_at_enu[2]),
                float(self.vfov_deg),
                float(self.ortho_gsd_m),
                float(alt),
                float(self.lens_model),
                float(self.shutter_mode),
                float(self.exposure_s),
            ],
            dtype=np.float64,
        )


@dataclass
class RenderResult:
    """Zero-copy multispectral + thermal + geometric AOV render buffers."""

    rgb: np.ndarray      # (H, W, 3) float32 sRGB display [0, 1]
    nir: np.ndarray      # (H, W) float32 850 nm reflectance-normalized radiance
    lwir_k: np.ndarray   # (H, W) float32 10.5 um brightness temperature (K)
    depth: np.ndarray    # (H, W) float32 range in meters (1e30 on sky miss)
    sem_id: np.ndarray   # (H, W) uint32 semantic class ID
    inst_id: np.ndarray  # (H, W) uint32 scene instance ID

    def to_torch(self, device: str | None = None) -> dict[str, Any]:
        """Convert render buffers to PyTorch tensors (zero-copy on CPU)."""
        import torch  # type: ignore[import-not-found]

        tensors = {
            "rgb": torch.from_numpy(self.rgb),
            "nir": torch.from_numpy(self.nir),
            "lwir_k": torch.from_numpy(self.lwir_k),
            "depth": torch.from_numpy(self.depth),
            "sem_id": torch.from_numpy(self.sem_id.astype(np.int64, copy=False)),
            "inst_id": torch.from_numpy(self.inst_id.astype(np.int64, copy=False)),
        }
        if device is not None and device != "cpu":
            tensors = {k: v.to(device) for k, v in tensors.items()}
        return tensors


@dataclass(frozen=True)
class CritiqueReport:
    """Structured Layer E self-critique diagnostics."""

    ground_clearance_m: float
    interpenetration_count: int
    target_coverage_frac: float
    target_occlusion_frac: float
    gsd_m: float
    solar_elevation_deg: float
    water_glint_angle_deg: float
    clipped_pixel_frac: float
    mean_snr_db: float
    motion_blur_px: float
    water_volume_rel_err: float
    orbital_energy_rel_err: float
    nan_inf_count: int
    overall_valid: bool

    @classmethod
    def from_array(cls, metrics: np.ndarray) -> "CritiqueReport":
        m = np.asarray(metrics, dtype=np.float32).ravel()
        if m.size < 14:
            raise BigSkyKernelError(f"expected at least 14 critique metrics, got {m.size}")
        return cls(
            ground_clearance_m=float(m[0]),
            interpenetration_count=int(round(float(m[1]))),
            target_coverage_frac=float(m[2]),
            target_occlusion_frac=float(m[3]),
            gsd_m=float(m[4]),
            solar_elevation_deg=float(m[5]),
            water_glint_angle_deg=float(m[6]),
            clipped_pixel_frac=float(m[7]),
            mean_snr_db=float(m[8]),
            motion_blur_px=float(m[9]),
            water_volume_rel_err=float(m[10]),
            orbital_energy_rel_err=float(m[11]),
            nan_inf_count=int(round(float(m[12]))),
            overall_valid=bool(float(m[13]) >= 0.5),
        )


_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _default_lib_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("BIGSKY_KERNEL_LIB")
    if env:
        out.append(Path(env))
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    out.append(repo_root / "build" / "libbigsky.so")
    out.append(repo_root / "build" / "libbigsky.dylib")
    out.append(here / "libbigsky.so")
    return out


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.bigsky_version_major.argtypes = []
    lib.bigsky_version_major.restype = ctypes.c_uint32

    lib.bigsky_version_minor.argtypes = []
    lib.bigsky_version_minor.restype = ctypes.c_uint32

    lib.bigsky_cabi_gpu_available.argtypes = []
    lib.bigsky_cabi_gpu_available.restype = ctypes.c_int32

    lib.bigsky_cabi_sierra_asset_count.argtypes = []
    lib.bigsky_cabi_sierra_asset_count.restype = ctypes.c_int32

    lib.bigsky_session_create.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
    lib.bigsky_session_create.restype = ctypes.c_uint64

    lib.bigsky_session_fork.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.bigsky_session_fork.restype = ctypes.c_uint64

    lib.bigsky_session_destroy.argtypes = [ctypes.c_uint64]
    lib.bigsky_session_destroy.restype = None

    lib.bigsky_session_step.argtypes = [
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        ctypes.c_double,
    ]
    lib.bigsky_session_step.restype = ctypes.c_int32

    lib.bigsky_session_mutate.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.bigsky_session_mutate.restype = ctypes.c_int32

    lib.bigsky_session_spawn_sierra_asset.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.bigsky_session_spawn_sierra_asset.restype = ctypes.c_int32

    lib.bigsky_session_render_zero_copy.argtypes = [
        ctypes.c_uint64,
        c_f64_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        c_f32_p,
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_uint64,
    ]
    lib.bigsky_session_render_zero_copy.restype = ctypes.c_int32

    lib.bigsky_session_save_png.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_uint64,
        c_f64_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.bigsky_session_save_png.restype = ctypes.c_int32

    lib.bigsky_session_critique.argtypes = [
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
    ]
    lib.bigsky_session_critique.restype = ctypes.c_int32

    lib.bigsky_session_state_json.argtypes = [
        ctypes.c_uint64,
        c_u8_p,
        ctypes.c_uint64,
    ]
    lib.bigsky_session_state_json.restype = ctypes.c_uint64

    lib.bigsky_rl_create.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
    lib.bigsky_rl_create.restype = ctypes.c_uint64

    lib.bigsky_rl_step.argtypes = [
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        ctypes.c_float,
        c_f32_p,
        ctypes.c_uint64,
        c_f32_p,
        ctypes.c_uint64,
        c_u8_p,
        ctypes.c_uint64,
    ]
    lib.bigsky_rl_step.restype = ctypes.c_int32

    lib.bigsky_rl_fork_env.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.bigsky_rl_fork_env.restype = ctypes.c_int32

    lib.bigsky_rl_destroy.argtypes = [ctypes.c_uint64]
    lib.bigsky_rl_destroy.restype = None

    return lib


def load_library(path: str | Path | None = None) -> ctypes.CDLL:
    """Load and configure `libbigsky.so` via `BIGSKY_KERNEL_LIB` or default build paths."""
    global _LIB, _LIB_PATH
    if path is not None:
        resolved = Path(path).resolve()
        return _configure_lib(ctypes.CDLL(str(resolved)))
    env = os.environ.get("BIGSKY_KERNEL_LIB")
    if _LIB is not None and (env is None or Path(env).resolve() == _LIB_PATH):
        return _LIB
    for cand in _default_lib_candidates():
        if cand.is_file():
            resolved = cand.resolve()
            _LIB = _configure_lib(ctypes.CDLL(str(resolved)))
            _LIB_PATH = resolved
            return _LIB
    raise FileNotFoundError(
        "libbigsky.so not found; build with "
        "`blood build pkg/kernel --release --opt 3 --lto thin --emit cdylib -o build/libbigsky.so` "
        "or set BIGSKY_KERNEL_LIB"
    )


def kernel_version() -> tuple[int, int]:
    """Return `(major, minor)` version of the loaded BigSky Blood kernel."""
    lib = load_library()
    return (int(lib.bigsky_version_major()), int(lib.bigsky_version_minor()))


def gpu_available() -> bool:
    """Return `True` when RTX/CUDA GPU acceleration is live in `libbigsky.so`."""
    lib = load_library()
    return int(lib.bigsky_cabi_gpu_available()) == 1


def sierra_asset_count() -> int:
    """Return count of discovered BigSky compiled C++20 `.so` procedural assets."""
    lib = load_library()
    return int(lib.bigsky_cabi_sierra_asset_count())


def _resolve_domain(domain: str | int) -> int:
    if isinstance(domain, int):
        return int(domain)
    key = domain.strip().lower()
    if key not in _DOMAIN_BY_NAME:
        raise ValueError(f"unknown domain {domain!r}; expected one of {sorted(_DOMAIN_BY_NAME)}")
    return _DOMAIN_BY_NAME[key]


def _pack_camera(cam: CameraSpec | dict[str, Any] | Sequence[float] | np.ndarray) -> np.ndarray:
    if isinstance(cam, CameraSpec):
        arr = cam.to_array()
    elif isinstance(cam, dict):
        spec = CameraSpec(
            pos_enu=tuple(cam.get("pos_enu", (-600.0, -680.0, 420.0))),  # type: ignore[arg-type]
            look_at_enu=tuple(cam.get("look_at_enu", (0.0, 0.0, 30.0))),  # type: ignore[arg-type]
            vfov_deg=float(cam.get("vfov_deg", 46.0)),
            ortho_gsd_m=float(cam.get("ortho_gsd_m", 0.0)),
            altitude_asl_m=float(cam.get("altitude_asl_m", -1.0)),
            lens_model=int(cam.get("lens_model", LENS_PINHOLE)),
            shutter_mode=int(cam.get("shutter_mode", SHUTTER_GLOBAL)),
            exposure_s=float(cam.get("exposure_s", 0.0)),
        )
        arr = spec.to_array()
    else:
        arr = np.ascontiguousarray(cam, dtype=np.float64).ravel()
        if arr.size < 12:
            padded = np.zeros(12, dtype=np.float64)
            padded[: arr.size] = arr
            if arr.size <= 6:
                padded[6] = 46.0
            arr = padded
    return np.ascontiguousarray(arr, dtype=np.float64)


class BigSkySession:
    """Resident BigSky multi-physics & multispectral simulation session."""

    def __init__(
        self,
        domain: str | int = "basin",
        seed: int = 42,
        detail_level: int = 1,
        *,
        lib_path: str | Path | None = None,
        _handle: int | None = None,
        _lib: ctypes.CDLL | None = None,
    ) -> None:
        self._lib = _lib if _lib is not None else load_library(lib_path)
        self._handle: int = 0
        if _handle is not None:
            self._handle = int(_handle)
        else:
            dom_id = _resolve_domain(domain)
            h = int(self._lib.bigsky_session_create(dom_id, int(seed), int(detail_level)))
            if h == 0:
                raise BigSkyKernelError("bigsky_session_create returned null handle")
            self._handle = h

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise BigSkyKernelError("BigSkySession has been closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            self._lib.bigsky_session_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "BigSkySession":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def fork(self, branch_seed: int) -> "BigSkySession":
        """Create an isolated counterfactual fork with a fresh child seed & replay token."""
        child_h = int(self._lib.bigsky_session_fork(self.handle, int(branch_seed)))
        if child_h == 0:
            raise BigSkyKernelError("bigsky_session_fork failed")
        return BigSkySession(_handle=child_h, _lib=self._lib)

    def step(self, controls: Sequence[float] | np.ndarray | None = None, dt: float = 0.05) -> None:
        """Advance coupled physics, micro-entities, hero FK, and TLAS by `dt` seconds."""
        if controls is None:
            arr = np.zeros(4, dtype=np.float32)
        else:
            arr = np.ascontiguousarray(controls, dtype=np.float32).ravel()
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(self._lib.bigsky_session_step(self.handle, ptr, int(arr.size), float(dt)))
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_session_step failed with code {rc}")

    def mutate(self, op: dict[str, Any] | str) -> None:
        """Apply a structured JSON mutation (`set_sun`, `set_atmo`, `set_clouds`, `ignite`, `spawn_sierra`)."""
        raw = op.encode("utf-8") if isinstance(op, str) else json.dumps(op).encode("utf-8")
        rc = int(self._lib.bigsky_session_mutate(self.handle, raw, len(raw)))
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_session_mutate failed with code {rc} for {raw.decode('utf-8', 'replace')}")

    def spawn_sierra_asset(
        self,
        asset_name: str,
        x: float,
        y: float,
        z: float = -9999.0,
        yaw_deg: float = 0.0,
        scale: float = 1.0,
        seed: int = 42,
    ) -> int:
        """Spawn any of BigSky's 475 compiled C++20 `.so` procedural assets directly into the scene.

        Passing ``z <= -9000.0`` (default) snaps the asset cleanly to local terrain elevation.
        Returns the spawned ``instance_id``.
        """
        raw = asset_name.encode("utf-8")
        inst_id = int(
            self._lib.bigsky_session_spawn_sierra_asset(
                self.handle,
                raw,
                len(raw),
                float(x),
                float(y),
                float(z),
                float(yaw_deg),
                float(scale),
                int(seed),
            )
        )
        if inst_id < 0:
            raise BigSkyKernelError(f"bigsky_session_spawn_sierra_asset({asset_name!r}) failed with code {inst_id}")
        return inst_id

    def render(
        self,
        cam: CameraSpec | dict[str, Any] | Sequence[float] | np.ndarray,
        width: int = 256,
        height: int = 256,
        spp: int = 2,
        *,
        color_profile: int = COLOR_AGX,
        use_gpu: bool = True,
    ) -> RenderResult:
        """Render multispectral + thermal + geometric AOVs zero-copy directly into NumPy arrays."""
        cam_arr = _pack_camera(cam)
        w = int(width)
        h = int(height)
        npx = w * h

        rgb = np.empty((h, w, 3), dtype=np.float32)
        nir = np.empty((h, w), dtype=np.float32)
        lwir_k = np.empty((h, w), dtype=np.float32)
        depth = np.empty((h, w), dtype=np.float32)
        sem_id = np.empty((h, w), dtype=np.uint32)
        inst_id = np.empty((h, w), dtype=np.uint32)

        rc = int(
            self._lib.bigsky_session_render_zero_copy(
                self.handle,
                cam_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(cam_arr.size),
                w,
                h,
                int(spp),
                int(color_profile),
                1 if use_gpu else 0,
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                npx * 3,
                nir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                npx,
                lwir_k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                npx,
                depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                npx,
                sem_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                npx,
                inst_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                npx,
            )
        )
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_session_render_zero_copy failed with code {rc}")
        return RenderResult(
            rgb=rgb,
            nir=nir,
            lwir_k=lwir_k,
            depth=depth,
            sem_id=sem_id,
            inst_id=inst_id,
        )

    def save_png(
        self,
        path: str | Path,
        cam: CameraSpec | dict[str, Any] | Sequence[float] | np.ndarray,
        width: int = 256,
        height: int = 256,
        spp: int = 2,
        *,
        channel: int = PNG_CHANNEL_RGB,
        use_gpu: bool = True,
    ) -> Path:
        """Render and save a PNG channel (`RGB`, `CIR`, `LWIR`, `NDVI`, `SWIR`, `SEMANTIC`, `DEPTH`)."""
        cam_arr = _pack_camera(cam)
        out_path = Path(path)
        raw_path = str(out_path).encode("utf-8")
        rc = int(
            self._lib.bigsky_session_save_png(
                self.handle,
                raw_path,
                len(raw_path),
                cam_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(cam_arr.size),
                int(width),
                int(height),
                int(spp),
                int(channel),
                1 if use_gpu else 0,
            )
        )
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_session_save_png failed with code {rc}")
        return out_path

    def critique(self) -> CritiqueReport:
        """Return structured Layer E physical & optical self-critique diagnostics."""
        metrics = np.zeros(14, dtype=np.float32)
        rc = int(
            self._lib.bigsky_session_critique(
                self.handle,
                metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                14,
            )
        )
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_session_critique failed with code {rc}")
        return CritiqueReport.from_array(metrics)

    def state(self) -> dict[str, Any]:
        """Return parsed JSON dictionary of live session state and physical counters."""
        empty = np.empty(0, dtype=np.uint8)
        need = int(
            self._lib.bigsky_session_state_json(
                self.handle,
                empty.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                0,
            )
        )
        if need == 0:
            raise BigSkyKernelError("bigsky_session_state_json returned empty payload")
        buf = np.empty(need, dtype=np.uint8)
        got = int(
            self._lib.bigsky_session_state_json(
                self.handle,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                need,
            )
        )
        return json.loads(bytes(buf[:got]).decode("utf-8"))


class BigSkyRlPool:
    """Vectorized `@derive(std.SoA)` multi-domain RL pool with zero-copy NumPy stepping."""

    def __init__(
        self,
        domain: str | int = "orbital",
        n_envs: int = 1024,
        seed: int = 42,
        *,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = load_library(lib_path)
        dom_id = _resolve_domain(domain)
        if dom_id > DOMAIN_RACING:
            raise ValueError("BigSkyRlPool supports domains 'orbital' (0), 'flight' (1), 'racing' (2)")
        self.domain = dom_id
        self.n_envs = int(n_envs)
        self._handle = int(self._lib.bigsky_rl_create(dom_id, self.n_envs, int(seed)))
        if self._handle == 0:
            raise BigSkyKernelError("bigsky_rl_create returned null handle")

        # Reusable preallocated output buffers for zero-copy hot stepping
        self._obs = np.empty((self.n_envs, RL_OBS_DIM), dtype=np.float32)
        self._rew = np.empty((self.n_envs,), dtype=np.float32)
        self._done = np.empty((self.n_envs,), dtype=np.uint8)

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise BigSkyKernelError("BigSkyRlPool has been closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            self._lib.bigsky_rl_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "BigSkyRlPool":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def step(
        self,
        actions: np.ndarray | Sequence[float] | None = None,
        dt: float = 0.0,
        *,
        out_obs: np.ndarray | None = None,
        out_rew: np.ndarray | None = None,
        out_done: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Step all environments zero-copy, returning `(obs[N, 8], rewards[N], dones[N])`."""
        if actions is None:
            act_arr = np.zeros((self.n_envs, RL_ACT_DIM), dtype=np.float32)
        else:
            act_arr = np.ascontiguousarray(actions, dtype=np.float32)

        obs = self._obs if out_obs is None else out_obs
        rew = self._rew if out_rew is None else out_rew
        done = self._done if out_done is None else out_done

        rc = int(
            self._lib.bigsky_rl_step(
                self.handle,
                act_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(act_arr.size),
                float(dt),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(obs.size),
                rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(rew.size),
                done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(done.size),
            )
        )
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_rl_step failed with code {rc}")
        return obs, rew, done

    def fork_env(self, src_env: int, dst_env: int, seed: int) -> None:
        """O(1) counterfactual fork of `src_env` state into `dst_env` with fresh `seed`."""
        rc = int(self._lib.bigsky_rl_fork_env(self.handle, int(src_env), int(dst_env), int(seed)))
        if rc != 0:
            raise BigSkyKernelError(f"bigsky_rl_fork_env({src_env} -> {dst_env}) failed with code {rc}")
