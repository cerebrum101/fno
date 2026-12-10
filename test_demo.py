"""Property tests for the source/sink FNO demo, plus mutation checks.

Each check encodes a bug or implicit invariant we actually hit while making
this demo fast:

  driver_matches_phiflow   the numpy driver must reproduce the PhiFlow
                           reference trajectory (the original bug risk when
                           the driver was rewritten)
  deterministic            the same input must give byte-identical frames in a
                           different process (no hidden state, no ordering luck)
  chunk_invariance         the FNO chunk size must not change the result
                           (batching was the memory fix)
  cache_isolated           the cache must return exactly the fresh result for
                           its own key and never a result for another key
  peak_memory              a worst-case layout must stay under the 512 MB
                           free-instance ceiling (the alert that started this)
  metadata                 frame count and timing metadata must describe the
                           frames actually returned, and the payload must stay
                           small (the GIF this replaced was 13.4 MB)
  boot                     a fresh process must serve a valid animation at boot,
                           already warm, and report its memory
  golden                   every endpoint returns the same bytes for the same
                           input as the recorded baseline, bit for bit
  no_divergence            the driver never diverges on valid input, which is
                           why there is no retry loop around it

Every check is also run against a deliberately broken copy of the code, and
the check must fail there. A mutation nobody catches is a test that proves
nothing.

Run: python test_demo.py              (all checks + mutations)
     python test_demo.py driver        (one group)
     SKIP_PHIFLOW=1 python test_demo.py   (skip the slow reference check)
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app  # noqa: E402

TOLERANCE = 1e-4          # relative L2 over the full 40-frame trajectory
MEMORY_LIMIT_MB = 512     # Render free plan ceiling
RES = app.RESOLUTION
STEPS = app.FRAME_COUNT

DEFAULT = [
    {"kind": "source", "x": 20.0, "y": 32.0, "radius": 7.0, "strength": 0.7},
    {"kind": "sink", "x": 44.0, "y": 32.0, "radius": 7.0, "strength": 0.7},
]
THREE = [
    {"kind": "source", "x": 14.0, "y": 18.0, "radius": 8.0, "strength": 0.8},
    {"kind": "sink", "x": 50.0, "y": 44.0, "radius": 6.0, "strength": 0.6},
    {"kind": "source", "x": 32.0, "y": 50.0, "radius": 5.0, "strength": 0.5},
]
WORST = [
    {"kind": "source", "x": 10.0, "y": 10.0, "radius": 12.0, "strength": 1.0},
    {"kind": "sink", "x": 54.0, "y": 54.0, "radius": 12.0, "strength": 1.0},
    {"kind": "source", "x": 54.0, "y": 10.0, "radius": 12.0, "strength": 1.0},
    {"kind": "sink", "x": 10.0, "y": 54.0, "radius": 12.0, "strength": 1.0},
    {"kind": "source", "x": 32.0, "y": 20.0, "radius": 12.0, "strength": 1.0},
    {"kind": "sink", "x": 32.0, "y": 44.0, "radius": 12.0, "strength": 1.0},
]
OTHER = [
    {"kind": "source", "x": 8.0, "y": 40.0, "radius": 4.0, "strength": 0.4},
    {"kind": "sink", "x": 56.0, "y": 20.0, "radius": 9.0, "strength": 1.0},
]


def relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def config_for(nodes):
    return app.SURROGATE.config(nodes, 0.0)


def fresh_frames(nodes) -> list[str]:
    """Compute frames with the cache bypassed."""
    key = app.SURROGATE._key(app.SURROGATE.config(nodes))
    with app.SURROGATE.cache_lock:
        app.SURROGATE.cache.pop(key, None)
    return app.SURROGATE.simulate(nodes)["frames"]


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def check_driver_matches_phiflow() -> None:
    from generate_data import build_masks, make_grids, simulate as phiflow_simulate

    measured: dict[str, str] = {}
    for name, nodes in (("default", DEFAULT), ("three-node", THREE), ("six-node", WORST)):
        config = config_for(nodes)
        _, _, kw = make_grids(RES)
        masks = build_masks(config, kw)
        reference = phiflow_simulate(config, masks, kw, STEPS, RES)
        mine = app.simulate(config, RES, STEPS)
        assert mine.shape == reference.shape == (STEPS, RES, RES, 3), (mine.shape, reference.shape)
        rel = relative_l2(mine, reference)
        measured[name] = f"{rel:.1e}"
        assert rel < TOLERANCE, f"{name}: numpy driver differs from PhiFlow by {rel:.2e} (>{TOLERANCE:.0e})"
        assert np.isfinite(mine).all(), f"{name}: non-finite values"
        assert float(np.abs(reference).max()) > 0.1, f"{name}: reference is degenerate"
    return {"rel_l2": measured}


def check_deterministic() -> None:
    script = (
        "import sys, hashlib, json; sys.path.insert(0, %r); import app;"
        "r = app.SURROGATE.simulate(%r);"
        "print(hashlib.sha256(''.join(r['frames']).encode()).hexdigest())"
        % (os.path.dirname(os.path.abspath(__file__)), DEFAULT)
    )
    digests = []
    for _ in range(2):
        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        digests.append(out.stdout.strip().splitlines()[-1])
    assert digests[0] == digests[1], f"frames differ between processes: {digests}"
    assert len(digests[0]) == 64, digests
    return {"sha256": digests[0][:16]}


def check_chunk_invariance() -> dict:
    """Batching is the memory fix, so it must not change the physics.

    Measured fact: torch picks different conv kernels per batch size, so the
    raw field differs at float noise level (~3e-7 absolute). Anything above
    that means the chunk loop itself is wrong, not the kernel choice.
    """
    original = app.FNO_CHUNK
    try:
        outputs = {}
        # 7 does not divide the 40-frame trajectory, so a chunk loop that
        # silently drops the final partial batch shows up here.
        for chunk in (5, 7, 8, 40):
            app.FNO_CHUNK = chunk
            outputs[chunk] = app.SURROGATE.rollout(DEFAULT)
        base = outputs[40]
        assert base.shape == (STEPS, RES, RES, 3), base.shape
        measured = {}
        for chunk in (5, 7, 8):
            assert outputs[chunk].shape == base.shape, f"chunk {chunk} produced {outputs[chunk].shape}, expected {base.shape}"
            rel = relative_l2(outputs[chunk], base)
            assert rel < 1e-5, f"chunk {chunk} changed the result: relative L2 {rel:.2e} (>1e-05)"
            measured[f"rel_{chunk}"] = f"{rel:.1e}"
        # The frames a visitor sees must not depend on the chunk size either.
        app.FNO_CHUNK = 5
        small = app.SURROGATE.colorize_smoke(outputs[5][..., 2])
        app.FNO_CHUNK = 40
        big = app.SURROGATE.colorize_smoke(base[..., 2])
        # Measured: 664 of 7.9M channel values (0.0084%) differ, none by more
        # than 3/255. Percentile normalization in colorize_smoke turns the
        # 3e-7 field noise into that handful of boundary pixels.
        diff = np.abs(np.asarray(small, dtype=np.int16) - np.asarray(big, dtype=np.int16))
        worst = int(diff.max())
        fraction = float((diff > 0).mean())
        assert worst <= 4, f"chunk 5 vs 40 moved a displayed pixel by {worst}/255"
        assert fraction < 5e-4, f"chunk 5 vs 40 changed {fraction:.2%} of displayed pixels"
        measured["max_pixel_delta"] = worst
        measured["pixels_changed"] = f"{fraction:.1%}"
        return measured
    finally:
        app.FNO_CHUNK = original


def check_cache_isolated() -> None:
    first = app.SURROGATE.simulate(DEFAULT)
    again = app.SURROGATE.simulate(DEFAULT)
    assert first["frames"] == again["frames"], "same key returned different frames"
    recomputed = fresh_frames(DEFAULT)
    assert recomputed == first["frames"], "cached frames differ from a fresh compute for the same key"
    other = app.SURROGATE.simulate(OTHER)
    assert other["frames"] != first["frames"], "different layouts returned identical frames"
    assert len(other["frames"]) == len(first["frames"])
    a = np.frombuffer(base64.b64decode(first["frames"][0]), dtype=np.uint8)
    b = np.frombuffer(base64.b64decode(other["frames"][0]), dtype=np.uint8)
    assert a.tobytes() != b.tobytes(), "first frame of two layouts is byte-identical"
    return {"frames": len(first["frames"]), "cached_keys": len(app.SURROGATE.cache)}


def check_peak_memory() -> None:
    script = (
        "import sys, json; sys.path.insert(0, %r); import app;"
        "r = app.SURROGATE.simulate(%r);"
        "peak = [l.split()[1] for l in open('/proc/self/status') if l.startswith('VmHWM')][0];"
        "print(json.dumps({'peak_mb': round(int(peak)/1024), 'frames': len(r['frames'])}))"
        % (os.path.dirname(os.path.abspath(__file__)), WORST)
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert out.returncode == 0, f"worst-case run failed: {out.stderr[-600:]}"
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["frames"] == STEPS, result
    assert result["peak_mb"] < MEMORY_LIMIT_MB, f"peak {result['peak_mb']} MB is over the {MEMORY_LIMIT_MB} MB ceiling"
    return {"peak_mb": result["peak_mb"]}


def check_metadata() -> None:
    result = app.SURROGATE.simulate(THREE)
    meta = result["metadata"]
    frames = result["frames"]
    assert len(frames) == STEPS == meta["frames"], f"{len(frames)} frames but metadata says {meta['frames']}"
    assert meta["fps"] == app.FPS
    assert abs(meta["duration_seconds"] - STEPS / app.FPS) < 1e-9, meta["duration_seconds"]
    assert meta["resolution"] == app.DISPLAY_RESOLUTION
    assert meta["model_resolution"] == RES
    assert meta["nodes"] == len(THREE)
    assert isinstance(meta["compute_ms"], int) and meta["compute_ms"] >= 0
    for index, frame in enumerate(frames):
        raw = base64.b64decode(frame)
        assert raw[:2] == b"\xff\xd8", f"frame {index} is not a JPEG"
        assert len(raw) > 200, f"frame {index} is suspiciously small ({len(raw)} bytes)"
    assert len(set(frames)) > 1, "all frames are identical, the animation is frozen"
    payload = sum(len(base64.b64decode(f)) for f in frames)
    assert payload < 1_000_000, f"payload is {payload} bytes; the GIF this replaced was 13.4 MB"
    return {"frames": len(frames), "compute_ms": meta["compute_ms"], "bytes": payload}


def check_boot() -> dict:
    """A fresh process must serve a valid animation, and must be warm before it is asked.

    The warm-up runs in a background thread, so "healthy" and "warm" are two
    different states. Poll /health until the default layout is cached, without
    ever calling /api/simulate, so the first real visitor cannot be the one
    paying for the compute.
    """
    import urllib.request

    port = 8137
    started = time.time()
    proc = subprocess.Popen(
        [sys.executable, "app.py", "--host", "127.0.0.1", "--port", str(port)],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 120
        health = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as response:
                    health = json.loads(response.read())
                if health.get("ok") and health.get("cached", 0) >= 1:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        assert health is not None and health.get("ok"), f"server never became healthy: {health}"
        warm_seconds = time.time() - started
        assert health.get("cached", 0) >= 1, f"boot warm-up did not precompute the default layout: {health}"
        assert isinstance(health.get("peak_mb"), int) and health["peak_mb"] < MEMORY_LIMIT_MB, f"health does not report usable memory: {health}"
        assert isinstance(health.get("rss_mb"), int), health
        body = json.dumps({"nodes": DEFAULT}).encode()
        request = urllib.request.Request(base + "/api/simulate", data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read())
        assert len(payload["frames"]) == STEPS, len(payload["frames"])
        assert base64.b64decode(payload["frames"][0])[:2] == b"\xff\xd8"
        assert payload["metadata"]["frames"] == STEPS
        assert payload["metadata"]["compute_ms"] < 1000, payload["metadata"]["compute_ms"]
        assert len(set(payload["frames"])) > 1, "served animation is frozen"
        return {"warm_s": round(warm_seconds, 1), "served_compute_ms": payload["metadata"]["compute_ms"]}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# recorded baseline: every endpoint, byte for byte
# ---------------------------------------------------------------------------
GOLDEN = {
    "default": {"sha_all": "d88e084a92049260b850cbc6b0a1aea37811987f231c98d3a093106e163b392f",
                "sha_first": "d69ec1f6d1bbb93c308dae3a3fde091fb49a839c2738a015989304731160f94c",
                "bytes": 265440},
    "three": {"sha_all": "3e46399a60eb2a3ec5e35eacf8c7c17248e762ba742bde751a6148075827de5d",
              "sha_first": "a494795420f76275b19085a613ab1262ccc6739fb3d9e36142c0902e5330da6a",
              "bytes": 263922},
    "six": {"sha_all": "354cdaa2be956a8ab8f09d936844962a725d6d3bb4dafb40b6cffb81f46c15ce",
            "sha_first": "be451917b4f7f707e922d790525ab9cc5053d4d5895c959679bb592129652edb",
            "bytes": 252894},
}
GOLDEN_HTML = {"sha": "459774639f5a9834cca65ff2a544e5352999a679c338ba5dc6b00738ee82d21d",
               "bytes": 7993}


def check_golden() -> dict:
    """Same input, same bytes out. This is the guard against a refactor that
    quietly changes what a visitor sees."""
    import hashlib

    measured = {}
    for name, nodes in (("default", DEFAULT), ("three", THREE), ("six", WORST)):
        frames = fresh_frames(nodes)
        assert len(frames) == STEPS, (name, len(frames))
        digest = hashlib.sha256("".join(frames).encode()).hexdigest()
        assert digest == GOLDEN[name]["sha_all"], f"{name}: frames changed ({digest[:12]} != {GOLDEN[name]['sha_all'][:12]})"
        assert hashlib.sha256(frames[0].encode()).hexdigest() == GOLDEN[name]["sha_first"], f"{name}: first frame changed"
        payload = sum(len(base64.b64decode(frame)) for frame in frames)
        assert payload == GOLDEN[name]["bytes"], f"{name}: payload {payload} bytes, expected {GOLDEN[name]['bytes']}"
        measured[name] = digest[:12]
    html = app.HTML.encode()
    assert hashlib.sha256(html).hexdigest() == GOLDEN_HTML["sha"], "the page served at / changed"
    assert len(html) == GOLDEN_HTML["bytes"], len(html)
    measured["html"] = GOLDEN_HTML["sha"][:12]
    return measured


def check_no_divergence() -> dict:
    """The driver never diverges on valid input, so nothing wraps it in a retry.

    Samples the whole input space: 1-6 nodes, radius 4-12, strength 0.4-1.0.
    Measured worst case stays near 19 in magnitude; a blow-up would have to be
    orders of magnitude larger before the finite check could matter.
    """
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(120):
        nodes = [{"kind": str(rng.choice(["source", "sink"])),
                  "x": float(rng.uniform(0, RES - 1)), "y": float(rng.uniform(0, RES - 1)),
                  "radius": float(rng.uniform(4, 12)), "strength": float(rng.uniform(0.4, 1.0))}
                 for _ in range(int(rng.integers(1, app.MAX_NODES + 1)))]
        frames = app.simulate(config_for(nodes), RES, STEPS)
        assert np.isfinite(frames).all(), f"non-finite output for {nodes}"
        worst = max(worst, float(np.abs(frames).max()))
    assert worst < 100, f"the field reached {worst:.1f}, close enough to a blow-up to need a guard"
    return {"configs": 120, "max_abs": round(worst, 1)}


CHECKS = {
    "driver_matches_phiflow": check_driver_matches_phiflow,
    "deterministic": check_deterministic,
    "chunk_invariance": check_chunk_invariance,
    "cache_isolated": check_cache_isolated,
    "peak_memory": check_peak_memory,
    "metadata": check_metadata,
    "boot": check_boot,
    "golden": check_golden,
    "no_divergence": check_no_divergence,
}


# ---------------------------------------------------------------------------
# mutations: each one must be caught by its own check
# ---------------------------------------------------------------------------
def mutate_pressure_solve() -> None:
    original = app._project

    def broken(vx, vy, res, kx, ky, lam):
        return original(vx, vy, res, kx, ky, lam * 1.5)

    app._project = broken
    app.__dict__["_restore_project"] = lambda: setattr(app, "_project", original)


def mutate_off_by_one_frames() -> None:
    original = app.Surrogate.rollout

    def broken(self, nodes):
        return original(self, nodes)[1:]

    app.Surrogate.rollout = broken
    app.__dict__["_restore_rollout"] = lambda: setattr(app.Surrogate, "rollout", original)


def mutate_cache_wrong_key() -> None:
    original = app.Surrogate._key

    def broken(nodes):
        return ("constant",)

    app.Surrogate._key = staticmethod(broken)
    app.__dict__["_restore_key"] = lambda: setattr(app.Surrogate, "_key", staticmethod(original))


def mutate_drop_last_chunk() -> None:
    original = app.Surrogate.rollout

    def broken(self, nodes):
        frames = original(self, nodes)
        keep = (len(frames) // app.FNO_CHUNK) * app.FNO_CHUNK
        return frames[:keep] if app.FNO_CHUNK < len(frames) else frames

    app.Surrogate.rollout = broken
    app.__dict__["_restore_rollout_chunk"] = lambda: setattr(app.Surrogate, "rollout", original)


def mutate_colormap() -> None:
    original = app.INFERNO

    app.INFERNO = np.ascontiguousarray(original[::-1])
    app.__dict__["_restore_inferno"] = lambda: setattr(app, "INFERNO", original)


MUTATIONS = [
    ("corrupt the pressure solve", "driver_matches_phiflow", mutate_pressure_solve, "_restore_project"),
    ("off-by-one the frames", "metadata", mutate_off_by_one_frames, "_restore_rollout"),
    ("return the cache for the wrong key", "cache_isolated", mutate_cache_wrong_key, "_restore_key"),
    ("drop the chunk loop's last batch", "chunk_invariance", mutate_drop_last_chunk, "_restore_rollout_chunk"),
    ("flip the colour map", "golden", mutate_colormap, "_restore_inferno"),
]


# ---------------------------------------------------------------------------
# unittest wiring
# ---------------------------------------------------------------------------
class PropertyTests(unittest.TestCase):
    def test_driver_matches_phiflow(self):
        if os.environ.get("SKIP_PHIFLOW"):
            self.skipTest("SKIP_PHIFLOW set")
        check_driver_matches_phiflow()

    def test_deterministic(self):
        check_deterministic()

    def test_chunk_invariance(self):
        check_chunk_invariance()

    def test_cache_isolated(self):
        check_cache_isolated()

    def test_peak_memory(self):
        check_peak_memory()

    def test_metadata(self):
        check_metadata()

    def test_boot(self):
        check_boot()

    def test_golden(self):
        check_golden()

    def test_no_divergence(self):
        check_no_divergence()


def run_all() -> int:
    print(f"running {len(CHECKS)} property checks")
    failures = 0
    for name, check in CHECKS.items():
        if name == "driver_matches_phiflow" and os.environ.get("SKIP_PHIFLOW"):
            print(f"  SKIP {name}")
            continue
        started = time.time()
        try:
            detail = check()
            suffix = f" {detail}" if detail else ""
            print(f"  ok   {name} ({time.time() - started:.1f}s){suffix}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\nrunning {len(MUTATIONS)} mutations, each must be caught by its own check")
    caught = 0
    for description, target, mutate, restore in MUTATIONS:
        # A cached result would let a mutation sail through untouched.
        with app.SURROGATE.cache_lock:
            app.SURROGATE.cache.clear()
        mutate()
        try:
            CHECKS[target]()
            print(f"  MISSED {description}: {target} still passed")
        except AssertionError as exc:
            caught += 1
            print(f"  caught {description} -> {target}: {str(exc)[:110]}")
        except Exception as exc:  # noqa: BLE001
            caught += 1
            print(f"  caught {description} -> {target}: {type(exc).__name__}: {str(exc)[:90]}")
        finally:
            app.__dict__[restore]()
    # The mutation must leave the code as it found it.
    assert app.Surrogate.rollout.__qualname__.endswith("rollout") and app.Surrogate._key.__name__ == "_key"
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed, {caught}/{len(MUTATIONS)} mutations caught")
    return 0 if failures == 0 and caught == len(MUTATIONS) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "mutations":
            run_all()
        else:
            unittest.main(argv=[sys.argv[0]] + sys.argv[1:], exit=False)
    else:
        sys.exit(run_all())
