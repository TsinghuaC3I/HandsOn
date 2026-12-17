"""Small visual-only details fitted in the recording model's local frames."""
import numpy as np
import trimesh


def lathe(profile, xyz=(0, 0, 0), axis="z"):
    """Turn a radial profile (mm) about one of the link axes."""
    m = trimesh.creation.revolve(np.asarray(profile) * .001, sections=48)
    if axis != "z":
        m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [0, 1, 0] if axis == "y" else [1, 0, 0]))
    m.apply_translation(np.asarray(xyz) * .001)
    return m


def spindle(radius, length, xyz, axis="z"):
    r, h = radius, length / 2
    b = min(.42, .4*h, .15*r)
    return lathe([(0, -h), (r-b, -h), (r, -h+b), (r, h-b), (r-b, h), (0, h)], xyz, axis)


def joint_covers(thumb):
    # The vendor MCP visual comprises a 1 mm plate and two 5 mm pins.
    # Close the space between the pivot and the proximal shell.
    r = 7.9 if thumb else 7.25
    yield "Yoke", "Alloy", spindle(r, 15.8, (2.4, 0, 0), "y")
    yield "Neck", "Hinge", spindle(r-.95, 8.1, (8., 0, 0), "x")
    for label, s in [("Outer", 1), ("Inner", -1)]:
        yield label+"Seat", "Gasket", spindle(3.55, .55, (2.4, s*7.89, 0), "y")
        yield label+"Pin", "Bearing", spindle(3.04, .71, (2.4, s*8.07, 0), "y")
        yield label+"Socket", "Hinge", spindle(1.26, .32, (2.4, s*8.39, 0), "y")


def arm_details(number, side):
    sign = 1 if side == "right" else -1
    if number == 4:
        yield "Retainer", "Gasket", lathe(
            [(42, -2.2), (45.1, -2.2), (45.5, -1.9), (45.5, 1.9), (45.1, 2.2),
             (42, 2.2), (42, -2.2)], (-10.5, 0, 133.8))
    elif number == 7:
        # Silver bearing and central drive socket on the otherwise white wrist.
        yield "Cap", "Bearing", spindle(12.2, 3.4, (0, 34.5*sign, 0), "y")
        yield "Seat", "Gasket", spindle(7.7, 1.1, (0, 36.2*sign, 0), "y")
        yield "Axle", "Hinge", spindle(5.9, 1.4, (0, 36.55*sign, 0), "y")
        yield "Flange", "Bearing", lathe(
            [(30, -2), (31.8, -2), (32, -1.7), (32, 1.7), (31.8, 2), (30, 2),
             (30, -2)], (0, 0, 87))
        for n, x in enumerate((-12, 12)):
            yield "Fastener"+str(n), "Bearing", spindle(3.2, 3.5, (x, sign*33.25, 67), "y")
