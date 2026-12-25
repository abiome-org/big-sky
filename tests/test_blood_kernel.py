"""Pytest integration suite for the BigSky Blood Simulation Kernel (`libbigsky.so`)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from bigsky.kernel import (
    COLOR_AGX,
    COLOR_MAXAR,
    LENS_ORTHO,
    PNG_CHANNEL_LWIR,
    PNG_CHANNEL_RGB,
    BigSkyRlPool,
    BigSkySession,
    CameraSpec,
    gpu_available,
    kernel_version,
    sierra_asset_count,
)


def test_library_load_version_gpu_and_sierra_assets() -> None:
    major, minor = kernel_version()
    assert major == 0
    assert minor >= 1

    has_gpu = gpu_available()
    assert isinstance(has_gpu, bool)

    n_assets = sierra_asset_count()
    assert n_assets >= 475, f"expected >=475 compiled Sierra C++20 .so assets, got {n_assets}"


def test_session_zero_copy_orbital_render_cpu_and_gpu(tmp_path: Path) -> None:
    cam = CameraSpec(
        pos_enu=(60.0, -40.0, 12000.0),
        look_at_enu=(60.0, -40.0, 0.0),
        ortho_gsd_m=24.0,
        altitude_asl_m=12000.0,
        lens_model=LENS_ORTHO,
    )
    with BigSkySession(domain="basin", seed=42, detail_level=0) as sess:
        st0 = sess.state()
        assert st0["domain_name"] == "basin"
        assert st0["replay_token"].startswith("bt1_")
        assert st0["instance_count"] > 100

        sess.mutate({"op": "set_sun", "elev_deg": 42.0, "azim_deg": 142.0})
        sess.mutate({"op": "set_clouds", "coverage": 0.30, "altitude_m": 1800.0, "wind_x": 8.0, "wind_y": 2.0})
        sess.step([0.0, 0.0, 0.0, 0.0], dt=0.05)

        # CPU pure-Blood path trace zero-copy into NumPy
        res_cpu = sess.render(cam, width=96, height=64, spp=2, color_profile=COLOR_MAXAR, use_gpu=False)
        assert res_cpu.rgb.shape == (64, 96, 3)
        assert res_cpu.rgb.dtype == np.float32
        assert res_cpu.nir.shape == (64, 96)
        assert res_cpu.lwir_k.shape == (64, 96)
        assert res_cpu.depth.shape == (64, 96)
        assert res_cpu.sem_id.shape == (64, 96) and res_cpu.sem_id.dtype == np.uint32
        assert res_cpu.inst_id.shape == (64, 96) and res_cpu.inst_id.dtype == np.uint32
        assert np.all(np.isfinite(res_cpu.rgb))
        assert np.all(np.isfinite(res_cpu.lwir_k))
        assert float(np.mean(res_cpu.depth < 1e20)) > 0.5
        assert float(np.max(res_cpu.lwir_k)) > 270.0

        crit_cpu = sess.critique()
        assert crit_cpu.overall_valid
        assert crit_cpu.nan_inf_count == 0
        assert crit_cpu.gsd_m == pytest.approx(24.0, rel=1e-3)
        assert crit_cpu.water_volume_rel_err < 0.05
        assert crit_cpu.orbital_energy_rel_err < 0.05

        # CUDA GPU zero-copy render when GPU available
        if gpu_available():
            res_gpu = sess.render(cam, width=128, height=96, spp=2, color_profile=COLOR_AGX, use_gpu=True)
            assert res_gpu.rgb.shape == (96, 128, 3)
            assert np.all(np.isfinite(res_gpu.rgb))
            assert float(np.mean(res_gpu.depth < 1e20)) > 0.5
            crit_gpu = sess.critique()
            assert crit_gpu.overall_valid
            assert crit_gpu.nan_inf_count == 0

        # Direct PNG saving from C-ABI (RGB + LWIR thermal)
        rgb_png = sess.save_png(tmp_path / "nadir_rgb.png", cam, width=64, height=48, spp=1, channel=PNG_CHANNEL_RGB, use_gpu=gpu_available())
        lwir_png = sess.save_png(tmp_path / "nadir_lwir.png", cam, width=64, height=48, spp=1, channel=PNG_CHANNEL_LWIR, use_gpu=gpu_available())
        assert rgb_png.is_file() and rgb_png.stat().st_size > 100
        assert lwir_png.is_file() and lwir_png.stat().st_size > 100
        assert rgb_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_session_spawn_sierra_475_asset_from_python() -> None:
    with BigSkySession(domain="basin", seed=77, detail_level=0) as sess:
        st_before = sess.state()
        inst_id = sess.spawn_sierra_asset("compact_hatchback_car.so", x=-240.0, y=520.0, yaw_deg=30.0, scale=1.0, seed=101)
        assert inst_id > 0
        st_after = sess.state()
        assert st_after["spawned_sierra_assets"] == st_before["spawned_sierra_assets"] + 1
        assert st_after["instance_count"] == st_before["instance_count"] + 1
        assert st_after["prototype_tri_count"] > st_before["prototype_tri_count"]

        cam = CameraSpec(
            pos_enu=(-252.0, 508.0, 34.0),
            look_at_enu=(-240.0, 520.0, 28.0),
            vfov_deg=45.0,
        )
        res = sess.render(cam, width=64, height=48, spp=2, use_gpu=gpu_available())
        assert np.all(np.isfinite(res.rgb))
        assert sess.critique().overall_valid


def test_session_fork_determinism_and_isolation() -> None:
    with BigSkySession(domain="racing", seed=1337, detail_level=0) as parent:
        parent.step([0.0, 0.5, 0.0], dt=0.04)
        st_p0 = parent.state()

        with parent.fork(9001) as fork_a, parent.fork(9001) as fork_b, parent.fork(9002) as fork_c:
            assert fork_a.state()["replay_token"] == fork_b.state()["replay_token"]
            assert fork_a.state()["replay_token"] != fork_c.state()["replay_token"]
            assert fork_a.state()["replay_token"] != st_p0["replay_token"]

            fork_a.step([0.3, 0.8, 0.0], dt=0.05)
            fork_b.step([0.3, 0.8, 0.0], dt=0.05)
            fork_c.step([-0.4, 0.0, 0.9], dt=0.05)

            assert fork_a.state()["step_count"] == st_p0["step_count"] + 1
            assert parent.state()["step_count"] == st_p0["step_count"]

            cam = CameraSpec(pos_enu=(-210.0, -218.0, 8.0), look_at_enu=(-190.0, -210.0, 2.5))
            ra = fork_a.render(cam, width=48, height=32, spp=1, use_gpu=False)
            rb = fork_b.render(cam, width=48, height=32, spp=1, use_gpu=False)
            assert np.allclose(ra.depth, rb.depth, atol=1e-5)
            assert np.allclose(ra.rgb, rb.rgb, atol=1e-5)


def test_rl_pool_1024_envs_throughput_and_fork_env() -> None:
    n_envs = 1024
    n_steps = 50
    actions = np.full((n_envs, 4), 0.15, dtype=np.float32)

    with BigSkyRlPool(domain="orbital", n_envs=n_envs, seed=42) as pool:
        obs, rew, done = pool.step(actions, dt=2.0)
        assert obs.shape == (n_envs, 8) and obs.dtype == np.float32
        assert rew.shape == (n_envs,) and rew.dtype == np.float32
        assert done.shape == (n_envs,) and done.dtype == np.uint8
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rew))

        # Counterfactual fork_env determinism + divergence
        pool.fork_env(0, 1, seed=7777)
        pool.fork_env(0, 2, seed=7777)
        actions[1] = [0.25, 0.25, 0.25, 0.25]
        actions[2] = [0.25, 0.25, 0.25, 0.25]
        obs1, rew1, _ = pool.step(actions, dt=2.0)
        assert np.allclose(obs1[1], obs1[2], atol=1e-6)
        assert float(rew1[1]) == pytest.approx(float(rew1[2]), abs=1e-6)

        actions[2] = [-0.95, -0.95, 0.0, 0.0]
        obs2, _, _ = pool.step(actions, dt=2.0)
        assert not np.allclose(obs2[1], obs2[2], atol=1e-4)

        # Throughput benchmark: 1024 envs x 50 steps = 51,200 env-steps
        t0 = time.perf_counter()
        for _ in range(n_steps):
            pool.step(actions, dt=2.0)
        elapsed = max(1e-6, time.perf_counter() - t0)
        env_steps_per_sec = (n_envs * n_steps) / elapsed
        assert env_steps_per_sec > 200_000.0, f"RL throughput too slow: {env_steps_per_sec:.0f} env-steps/s"
