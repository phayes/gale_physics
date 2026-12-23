"""Give the ship its Blender materials using the painted surfaces and separate
settings for glass and dark recesses."""

import os

import bpy

from .textures import SETS

# Sails, flags and gold leaves are thin sheets, so show both of their faces.
CLOTH = {n for n in SETS if n.startswith(("sail_", "flag_"))}

# For untextured surfaces, specify base colour, metalness, roughness, glow colour and
# glow strength.
PLAIN = {
    "glass": ((.030, .036, .040), 0.0, .07, (1.0, .42, .10), .035),
    "lantern_glass": ((.85, .48, .14), 0.0, .15, (1.0, .42, .09), 1.0),
    "dark": ((.008, .007, .006), 0.0, .95, None, 0),
}


def _image(folder, name, suffix):
    path = os.path.join(folder, f"{name}_{suffix}.png")
    if not os.path.exists(path):
        return None
    img = bpy.data.images.load(path)
    img.name = f"{name}_{suffix}"
    img.colorspace_settings.name = "sRGB" if suffix == "colour" else "Non-Color"
    return img


def make(folder):
    """Load the texture sets from `folder` and return the Blender materials by name."""
    out = {}
    for name in list(SETS) + list(PLAIN):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = nodes["Principled BSDF"]
        mat.use_backface_culling = name not in CLOTH and name != "gilt"
        out[name] = mat

        if name in PLAIN:
            colour, metal, rough, glow, power = PLAIN[name]
            bsdf.inputs["Base Color"].default_value = (*colour, 1)
            bsdf.inputs["Metallic"].default_value = metal
            bsdf.inputs["Roughness"].default_value = rough
            if glow:
                bsdf.inputs["Emission Color"].default_value = (*glow, 1)
                bsdf.inputs["Emission Strength"].default_value = power
            continue

        # Multiply the paint by the shadows stored at each vertex, leaving cloth free of
        # fixed shadows.
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = _image(folder, name, "colour")
        if name in CLOTH:
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            shade, mix = nodes.new("ShaderNodeVertexColor"), nodes.new("ShaderNodeMix")
            shade.layer_name = "shade"
            mix.data_type, mix.blend_type, mix.inputs["Factor"].default_value = "RGBA", "MULTIPLY", 1.0
            links.new(tex.outputs["Color"], mix.inputs[6])
            links.new(shade.outputs["Color"], mix.inputs[7])
            links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        normal =_image(folder, name, "normal")
        if normal:
            t, n = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeNormalMap")
            t.image = normal
            links.new(t.outputs["Color"], n.inputs["Color"])
            links.new(n.outputs["Normal"], bsdf.inputs["Normal"])
        surface = _image(folder, name, "orm")
        if surface:
            t, s = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeSeparateColor")
            t.image = surface
            links.new(t.outputs["Color"], s.inputs["Color"])
            links.new(s.outputs["Green"], bsdf.inputs["Roughness"])
            links.new(s.outputs["Blue"], bsdf.inputs["Metallic"])
        else:
            bsdf.inputs["Roughness"].default_value = .9
    return out


def let_light_through():
    """Let light shine through sails and flags in Blender renders. The exported glTF
    omits this effect."""
    for mat in bpy.data.materials:
        if mat.name.split(".")[0] not in CLOTH or not mat.use_nodes:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
        base = bsdf.inputs["Base Color"].links[0].from_socket
        through, blend = nodes.new("ShaderNodeBsdfTranslucent"), nodes.new("ShaderNodeMixShader")
        blend.inputs["Fac"].default_value = .42
        links.new(base, through.inputs["Color"])
        links.new(bsdf.outputs[0], blend.inputs[1])
        links.new(through.outputs[0], blend.inputs[2])
        links.new(blend.outputs[0], out.inputs["Surface"])
