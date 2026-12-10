"""
generate_data.py -- the PhiFlow reference driver the numpy driver is checked against.

The demo runs a numpy MAC scheme (app.simulate). This module is the same scheme
written in PhiFlow, kept so test_demo.py can compare the two trajectories frame
by frame. Nothing in the request path imports it.

    python -c "import generate_data"   # needs phiflow installed
"""

import numpy as np
from phi.flow import *


def make_grids(res):
    kw = dict(x=res, y=res, bounds=Box(x=res, y=res))
    smoke = CenteredGrid(0, extrapolation.PERIODIC, **kw)
    velocity = StaggeredGrid(0, extrapolation.PERIODIC, **kw)
    return smoke, velocity, kw


def build_masks(config, kw):
    """Per-item smooth spherical masks, matching app.mask_for."""
    masks = []
    for item in config:
        geom = Sphere(center=tensor((item["x"], item["y"]), channel(vector="x,y")),
                      radius=item["radius"])
        masks.append(CenteredGrid(geom, extrapolation.PERIODIC, **kw))
    return masks


def simulate(config, masks, kw, steps, res):
    smoke, velocity, _ = make_grids(res)
    frames = np.zeros((steps, res, res, 3), dtype=np.float32)
    solve = Solve(rank_deficiency=1, rel_tol=1e-3, abs_tol=1e-3)  # tolerant + periodic-safe

    for t in range(steps):
        for item, mask in zip(config, masks):
            if item["kind"] == "source":
                smoke = smoke + item["strength"] * 0.6 * mask
            else:
                smoke = smoke * (1 - item["strength"] * 0.8 * mask)
        smoke = advect.mac_cormack(smoke, velocity, dt=1)

        velocity = advect.semi_lagrangian(velocity, velocity, dt=1)
        for item, mask in zip(config, masks):
            if item["kind"] == "source":
                force = (item["strength"] * mask) * item["dir"]
                velocity = velocity + force @ velocity
            else:
                drag = (item["strength"] * 0.5 * mask) @ velocity
                velocity = velocity * (1 - drag)
        velocity, _ = fluid.make_incompressible(velocity, (), solve)

        v = velocity.at_centers().values.numpy("y,x,vector")     # (res,res,2)
        s = smoke.values.numpy("y,x")[..., None]                  # (res,res,1)
        frames[t] = np.concatenate([v, s], axis=-1)
    return frames
