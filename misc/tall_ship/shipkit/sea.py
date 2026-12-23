"""Surround the ship with waves and evening clouds for renders with `--sea`. The
scene changes stay out of the ship export."""

import math

import bpy
import numpy as np

from . import design as d
from .kit import smooth, to_blender

SWELL_DIRECTION = (-.35, -.94)  # Waves travel towards starboard and slightly aft.


def waves(x, y, seed=12, count=90):
    """Return water height, forward and sideways shifts and a measure of crest
    sharpness at each ship position."""
    rng = np.random.default_rng(seed)
    main = math.atan2(SWELL_DIRECTION[1], SWELL_DIRECTION[0])
    h, sx, sy, crest = (np.zeros_like(x) for _ in range(4))
    for i in range(count):
        long = 62.0 * (.965 ** i) ** 1.35 if i < 70 else rng.uniform(.9, 2.6)
        a = main + rng.normal(0, .34 + .5 * i / count)
        k = 2 * math.pi / long
        amp = .0085 * long ** .90 * rng.uniform(.5, 1.25)
        phase = k * (math.cos(a) * x + math.sin(a) * y) + rng.uniform(0, 6.283)
        # Fade distant ripples to avoid speckling near the horizon.
        fade = np.clip(1.6 - np.hypot(x, y) / (long * 70), 0, 1)
        c, s = np.cos(phase) * fade, np.sin(phase) * fade
        h += amp * c
        sx -= .85 * amp * math.cos(a) * s
        sy -= .85 * amp * math.sin(a) * s
        crest += k * amp * c
    return h, sx, sy, crest


def add(detail=1):
    """Add water and clouds and tilt the ship in the wind. A `detail` of 2 doubles
    the grid resolution in both directions."""
    # Concentrate the circular grid's points near the ship where waves show the most
    # detail.
    nr, na = 620 * detail, 900 * detail
    r = np.concatenate([np.linspace(0.5, 60, nr // 2, endpoint=False), 60 * (7000 / 60) ** np.linspace(0, 1, nr - nr // 2)])
    a = np.linspace(0, 2 * math.pi, na, endpoint=False)
    x, y = r[:, None] * np.cos(a), r[:, None] * np.sin(a)
    h, sx, sy, crest = waves(x, y)

    # Flatten the waves beside the hull and raise a ridge of water ahead of the bow.
    z0 = np.zeros_like(x)
    side = np.where((x > -22) & (x < 22.6), d.half(np.clip(x, -21.7, 22.6), z0 + .1), 0)
    off = np.maximum(np.abs(y) - side, 0)
    along = np.maximum(np.maximum(x - 22.7, -22 - x), 0)
    dist = np.hypot(off, along)
    calm = .45 + .55 * smooth(dist / 14)
    aft = 22.7 - x
    arm = np.abs(y) - (.3 + aft * .36)
    v = np.where(aft > -1, np.exp(-(arm / (.7 + .055 * np.maximum(aft, 0))) ** 2) * np.exp(-np.maximum(aft, 0) / 34), 0)
    ridge = 1.15 * np.exp(-((aft - 1.8) / 3.0) ** 2) * np.exp(-(off / 1.5) ** 2) - .35 * np.exp(-((aft - 15) / 9.0) ** 2) * np.exp(-(off / 3.0) ** 2)
    ridge = ridge + .55 * np.exp(-((aft - 43) / 7.0) ** 2) * np.exp(-(off / 3.0) ** 2)
    h = h * calm + ridge + .62 * v
    wake = np.where(x < -20, np.exp(-(y / (3.2 + .06 * np.maximum(-20 - x, 0))) ** 2) * np.exp(-np.maximum(-20 - x, 0) / 85), 0)

    # Gather foam against the hull, around the bow wave, behind the stern and on steep
    # crests.
    hugging = np.exp(-(dist / (.35 + .022 * np.clip(aft, 0, 46))) ** 1.3) * (dist > 0)
    spread = np.exp(-(off / (.8 + .05 * np.clip(aft, 0, 50))) ** 2) * (aft > -.5) * (aft < 46) * .85
    foam = np.clip(1.05 * hugging + .95 * v ** 1.3 + .9 * wake + .8 * spread, 0, 1.2) + 1.1 * smooth((crest - .62) / .55) * (dist > 6)

    pts = np.stack([x + sx * calm, y + sy * calm, h], -1)
    me = bpy.data.meshes.new("Sea")
    n = nr * na
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(na), indexing="ij")
    k = (j + 1) % na
    quads = np.stack([i * na + j, (i + 1) * na + j, (i + 1) * na + k, i * na + k], -1).reshape(-1, 4)
    me.vertices.add(n)
    me.vertices.foreach_set("co", to_blender(pts.reshape(-1, 3)).ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4))
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    me.update(calc_edges=True)
    for name, value in (("foam", foam), ("height", h)):
        me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", value.ravel().astype(np.float32))
    me.materials.append(water())
    ob = bpy.data.objects.new("Sea", me)
    bpy.context.scene.collection.objects.link(ob)

    clouds()
    ship = bpy.data.objects.get("Ship")
    if ship:
        # Tilt the ship away from the wind and raise its bow slightly.
        ship.rotation_mode = "XYZ"
        ship.rotation_euler = (math.radians(-1.1), math.radians(-4.5), 0)
        ship.location.z = .10


def water():
    mat = bpy.data.materials.new("Sea")
    mat.use_nodes = True
    n, l = mat.node_tree.nodes, mat.node_tree.links
    bsdf = n["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value, bsdf.inputs["IOR"].default_value = .06, 1.33

    # Tint the wave tops greener than the deep water.
    height, foam = n.new("ShaderNodeAttribute"), n.new("ShaderNodeAttribute")
    height.attribute_name, foam.attribute_name = "height", "foam"
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = .30, (.004, .017, .026, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 1.0, (.020, .115, .115, 1)
    half = n.new("ShaderNodeMapRange")
    half.inputs[1].default_value, half.inputs[2].default_value = -2.2, 2.0
    l.new(height.outputs["Fac"], half.inputs[0])
    l.new(half.outputs[0], ramp.inputs[0])
    l.new(ramp.outputs[0], bsdf.inputs["Base Color"])

    # Add fine ripples to catch the light.
    geo, a, b = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeTexNoise"), n.new("ShaderNodeTexNoise")
    for t, scale, detail in ((a, 1.1, 5), (b, 5.5, 4)):
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, detail
        l.new(geo.outputs["Position"], t.inputs["Vector"])
    add_, bump = n.new("ShaderNodeMath"), n.new("ShaderNodeBump")
    add_.operation = "MULTIPLY_ADD"
    add_.inputs[1].default_value = .22
    l.new(b.outputs["Fac"], add_.inputs[0])
    l.new(a.outputs["Fac"], add_.inputs[2])
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = .55, .30
    l.new(add_.outputs[0], bump.inputs["Height"])
    l.new(bump.outputs[0], bsdf.inputs["Normal"])

    # Break up the white foam into fine strands.
    lace, cut, white, mix = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeMapRange"), n.new("ShaderNodeBsdfPrincipled"), n.new("ShaderNodeMixShader")
    lace.inputs["Scale"].default_value, lace.inputs["Detail"].default_value, lace.inputs["Distortion"].default_value = 1.5, 9, 1.2
    lace.inputs["Roughness"].default_value = .68
    l.new(geo.outputs["Position"], lace.inputs["Vector"])
    s = n.new("ShaderNodeMath")
    s.operation = "MULTIPLY_ADD"
    s.inputs[1].default_value = .72
    l.new(foam.outputs["Fac"], s.inputs[0])
    l.new(lace.outputs["Fac"], s.inputs[2])
    cut.inputs[1].default_value, cut.inputs[2].default_value = .80, 1.12
    l.new(s.outputs[0], cut.inputs[0])
    white.inputs["Base Color"].default_value, white.inputs["Roughness"].default_value = (.78, .82, .82, 1), .7
    l.new(cut.outputs[0], mix.inputs[0])
    l.new(bsdf.outputs[0], mix.inputs[1])
    l.new(white.outputs[0], mix.inputs[2])
    l.new(mix.outputs[0], n["Material Output"].inputs["Surface"])
    return mat


def clouds():
    """Streak the sky with evening clouds that brighten towards the sun."""
    world = bpy.context.scene.world
    n, l = world.node_tree.nodes, world.node_tree.links
    sky = next(q for q in n if q.type == "TEX_SKY")
    back = n["Background"]
    coord, sep = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ")
    l.new(coord.outputs["Generated"], sep.inputs[0])

    # Find where each line of sight meets the cloud layer.
    lift, over, scaled = n.new("ShaderNodeMath"), n.new("ShaderNodeVectorMath"), n.new("ShaderNodeVectorMath")
    lift.operation, lift.inputs[1].default_value = "ADD", .10
    l.new(sep.outputs[2], lift.inputs[0])
    over.operation = "DIVIDE"
    l.new(coord.outputs["Generated"], over.inputs[0])
    l.new(lift.outputs[0], over.inputs[1])
    scaled.operation = "MULTIPLY"
    scaled.inputs[1].default_value = (.55, 1.25, .5)
    l.new(over.outputs[0], scaled.inputs[0])
    noise, ramp = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeValToRGB")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 1.25, 10
    noise.inputs["Roughness"].default_value, noise.inputs["Distortion"].default_value = .58, .35
    l.new(scaled.outputs[0], noise.inputs["Vector"])
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = .43, .70
    l.new(noise.outputs["Fac"], ramp.inputs[0])

    # Shift from warm sunlight to muted reds across the sky.
    sun, dot = next(o for o in bpy.data.objects if o.name == "Sun"), n.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = sun.matrix_basis.to_3x3().col[2]
    l.new(coord.outputs["Generated"], dot.inputs[0])
    tint = n.new("ShaderNodeValToRGB")
    e = tint.color_ramp.elements
    e[0].position, e[0].color = .0, (.52, .30, .30, 1)
    e[1].position, e[1].color = 1.0, (3.4, 1.45, .42, 1)
    m = e.new(.55)
    m.color = (1.15, .56, .32, 1)
    rng = n.new("ShaderNodeMapRange")
    rng.inputs[1].default_value = -1
    l.new(dot.outputs["Value"], rng.inputs[0])
    l.new(rng.outputs[0], tint.inputs[0])
    gain, fac, mix = n.new("ShaderNodeVectorMath"), n.new("ShaderNodeMath"), n.new("ShaderNodeMix")
    gain.operation, gain.inputs[1].default_value = "MULTIPLY", (2.3, 2.3, 2.3)
    l.new(tint.outputs[0], gain.inputs[0])
    fac.operation, fac.inputs[1].default_value = "MULTIPLY", .80
    l.new(ramp.outputs[0], fac.inputs[0])
    mix.data_type = "RGBA"
    l.new(fac.outputs[0], mix.inputs[0])
    l.new(sky.outputs[0], mix.inputs[6])
    l.new(gain.outputs[0], mix.inputs[7])
    l.new(mix.outputs[2], back.inputs[0])
