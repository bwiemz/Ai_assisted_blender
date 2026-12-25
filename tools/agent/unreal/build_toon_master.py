# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Build BlenderAgent's toon master materials in Unreal Editor 5.9: ``/Game/BlenderAgent/M_AgentToon``
and ``/Game/BlenderAgent/M_AgentOutline``, which the Unreal script of a toon export
(``agent.export.export_asset(..., toon=True)``) parents ``MI_<name>`` and ``MI_<name>_Outline``
to, ``/Game/BlenderAgent/M_AgentMask``, which the lookdev gym (``gym.py``) puts on every slot
for its silhouette shots, ``/Game/BlenderAgent/M_AgentVAT`` and ``M_AgentFlipbook``, which the
effects ``fx.py`` makes parent its instances to, and ``/Game/BlenderAgent/M_AgentPostOutline``,
the post-process outline a toon rig's ``outline`` puts in the gym's post-process volume. Run it inside the editor with a renderer (materials only compile with one)::

    python3 -c "import sys; sys.path.insert(0, 'tools/agent/unreal'); import ue; \\
        print(ue.run_script(ue.make_project(Path('~/BlenderAgent/ue/AgentCheck')), \\
        Path('tools/agent/unreal/build_toon_master.py'), render=True))"

or from the editor's Output Log (``py "<this file>"``). Run again, it rebuilds the graphs in place,
so the instances made from them keep their parent.

**M_AgentToon** shades as ``agent.toon.shade`` does, in Custom HLSL: the ILM threshold (green)
softened by ``ShadowSoftness`` against the half-Lambert term, the face SDF (its red channel:
Unreal's half-float textures have one) with the light's angle around the head (``FaceForward``, ``FaceUp``), mirrored at ``SDFMirrorU`` for a light on the
right, on the face only (the face group's weight in UV channel ``FaceMaskUV``'s u), the hair's
shadow (``HairShadow``'s red multiplying lit), the ramp tint the ILM alpha picks, the shadow tint,
the rim, the ILM-masked specular and the hair's angel ring (``Highlight``'s red at UV channel
``HighlightUV``, times lit, added as white). The polish (``agent.polish``'s material operators,
baked by the export to ``PolishMask``) moves the threshold by (B - 0.5) × 2 × ``RoughBreakup``,
wears the colour toward white by R × ``EdgeWear``, tints it toward itself × ``AOTintColor`` by
G × ``AOTint`` and multiplies it by lerp(``GradientBottom``, ``GradientTop``, A); its defaults
(0, 0, 0, 1, 1) change nothing. With ``AlphaFromAttribute`` its opacity mask is u of
UV channel ``AlphaUV`` (the strand-tip alpha the export bakes there), and with
``AlphaFromBaseColor`` that times ``BaseColor``'s alpha (lace); the export's Unreal script sets
such an instance's blend mode to Masked, clip 0.5, so it is cut where ``toon.shade`` cuts.
Each optional part of the shading compiles only behind its static switch (``FEATURES``: the ILM's
threshold and specular, the ramp, the rim, the highlight, the hair's shadow, the polish; ``FaceSDF``
the face's), so an instance pays for what its asset uses: the export sets them from the contract
(``agent.toon.feature_flags``). They are on by default, which is what an export written before them
gets: the whole shader. A value or texture set by hand on an instance whose switch is off does
nothing until the switch is on. The colour is the
emissive of a Substrate Toon BSDF whose own base colour is black, times the colour of the
scene's main directional light (the first movable or stationary one); with no such light it is
lit from ``agent.toon``'s default direction, white. The BSDF's ToonProfile pin is a ``ToonProfile``
parameter (``TP_AgentToon``, a default profile: its ramp curves need C++).

**M_AgentOutline** is the inverted hull as an overlay: world-position offset along the smooth
outline normal in the vertex colour (``rgb = 0.5 n + 0.5`` in the corner's tangent frame, as
``agent.normals.smooth_normals_to_attribute`` writes it; ``OutlineFromVertexColor`` off: the
vertex normal) times ``OutlineWidth`` (centimetres) times the vertex colour's alpha; unlit
``OutlineColor``; masked to back faces (``TwoSidedSign < 0``) and, with ``AlphaFromAttribute``,
to where u of UV channel ``AlphaUV`` is at least 0.5, as the surface is, and with
``AlphaFromBaseColor`` times its ``BaseColor``'s alpha at UV channel 0.

**M_AgentMask** is unlit emissive white, two-sided, with no parameters: on black, the shot of a
mesh wearing it is its silhouette.

M_AgentToon, M_AgentOutline and M_AgentMask are built for skeletal meshes, morph targets, clothing
and static lighting. Without a usage a mesh needs, Unreal sets it when the material goes on and
recompiles, drawing the default material until it is done: a cloth character's mask shots would
show that, not white.

**M_AgentPostOutline** is a post-process material after tonemapping (a Substrate Post Process):
the scene's colour, with ``Color`` (display RGB: exposure and grading are done) where a Sobel
filter of the scene's depth or of its world normals, sampled ``Width`` pixels apart, finds an
edge: the depth's gradient as a fraction of the depth there above ``DepthThreshold``, or, on a
surface, the normals' above ``NormalThreshold``. Its defaults are ``POST_OUTLINE_SCALARS`` and
black.

**M_AgentVAT** plays a vertex animation texture (``agent.vfx.export_vat``'s) on a Niagara mesh
particle: each vertex reads the texel at its index (UV channel ``VATUV``, flipped to Unreal's v)
moved down ``Frame`` × ``RowsPerFrame`` / ``Height`` (``Frame`` below 0: the frame the particle's
age picks, ``floor(age × FrameCount)``, clamped), point-sampled from ``PositionTex`` and
``NormalTex``; the offset is the texel dotted with the rows ``OffsetX``, ``OffsetY``, ``OffsetZ``
(the texture's axes and units to the mesh's local centimetres), the normal likewise with
``NormalX``, ``NormalY``, ``NormalZ``, both turned from the particle's local space to the world's.
Two-sided, a Substrate slab of ``Color``; ``Mask`` at 1 turns it unlit white (``fx.py``'s
silhouette shot).

**M_AgentFlipbook** draws a Niagara sprite's sub-image of ``Texture`` (a SubUV sample: the
renderer's sub-image grid and the particle's sub-image index pick the cell, unblended),
translucent and unlit: its colour times the particle colour, its opacity the texture's alpha times
the particle's.

**M_AgentToonUnlit** is made by ``toon_variants.py`` alone, to be measured against M_AgentToon: the
same graph on a Substrate Unlit BSDF. No export uses it.

Every parameter of the toon contract (``agent.toon.contract``) is a parameter of M_AgentToon by
the same name; DrawOverHair (the CPU view's drawing over hair) and ExpressionAtlas (an eye's
expression cells) are declared for the contract and do not change the look yet. The script reports through ``AGENT_UE {json}`` log lines (``ue.results``):
the Toon BSDF's pins, each material's compile errors and parameter names. The editor quits when
it returns (with exit code 1 when it raised).
"""

# pyright: basic

import hashlib
import json
import struct
import zlib
from pathlib import Path

import unreal

FOLDER = "/Game/BlenderAgent"
TOON = "M_AgentToon"
OUTLINE = "M_AgentOutline"
MASK = "M_AgentMask"
VAT = "M_AgentVAT"
FLIPBOOK = "M_AgentFlipbook"
POST_OUTLINE = "M_AgentPostOutline"
PROFILE = "TP_AgentToon"
LIBRARY = unreal.MaterialEditingLibrary

#: Texture parameter -> (default texture's RGBA 0-255, sRGB, compression, sampler type): what the
#: export's Unreal script imports for that key (the contract's sRGB files colour, SDF 16-bit linear,
#: the rest masks). The ILM default is ``agent.toon``'s look without one: no specular, threshold
#: 0.5, ramp 0 (alpha 1/255, not 0: Unreal refills the colour of fully transparent PNG pixels).
#: HairShadow multiplies lit, so it defaults to white; Highlight is added, so to black. PolishMask
#: defaults to no wear, no AO tint, breakup 0.5 (none) and the gradient's middle (a multiplier of 1).
TEXTURES = {
    "BaseColor": ((255, 255, 255, 255), True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "ILM": ((0, 128, 0, 1), False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
    "SDF": ((255, 255, 255, 255), False, "TC_HALF_FLOAT", "SAMPLERTYPE_LINEAR_COLOR"),
    "Highlight": ((0, 0, 0, 255), False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
    "HairShadow": ((255, 255, 255, 255), False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
    "ExpressionAtlas": ((255, 255, 255, 255), True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "PolishMask": ((0, 0, 128, 128), False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
}
#: Scalar parameters and their defaults (``ToonSettings``'s; a UV channel of -1: none).
SCALARS = {"ShadowSoftness": 0.02, "SpecularSize": 0.05, "Rim": 0.0, "OutlineWidth": 0.2, "RampCount": 0.0,
           "SDFMirrorU": 0.5, "FaceMaskUV": -1.0, "HighlightUV": -1.0, "AlphaUV": -1.0,
           "EdgeWear": 0.0, "AOTint": 0.0, "RoughBreakup": 0.0, "GradientTop": 1.0, "GradientBottom": 1.0}
#: Vector parameters and their defaults (directions in Unreal's axes: the face looks along +Y).
VECTORS = {"ShadowTint": (0.6, 0.6, 0.7, 1.0), "OutlineColor": (0.05, 0.05, 0.05, 1.0),
           "RampTint0": (1.0, 1.0, 1.0, 1.0), "RampTint1": (1.0, 1.0, 1.0, 1.0),
           "RampTint2": (1.0, 1.0, 1.0, 1.0), "RampTint3": (1.0, 1.0, 1.0, 1.0),
           "FaceForward": (0.0, 1.0, 0.0, 0.0), "FaceUp": (0.0, 0.0, 1.0, 0.0), "AOTintColor": (1.0, 1.0, 1.0, 1.0)}
#: Static switches and their defaults: those of ``FEATURES`` on, so that an instance made by an export
#: from before them shades as it did.
FLAGS = {"FaceSDF": False, "DrawOverHair": False, "OutlineFromVertexColor": True, "AlphaFromAttribute": False,
         "AlphaFromBaseColor": False, "UseILM": True, "UseRamp": True, "UseRim": True, "UseHighlight": True,
         "UseHairShadow": True, "UsePolish": True}
#: The switches that each compile one part of ``_SHADE`` in, by the input that says so there.
FEATURES = ("UseILM", "UseRamp", "UseRim", "UseHighlight", "UseHairShadow", "UsePolish")
#: The switch that compiles ``_RESERVED`` in: no contract's, and nothing needs it on.
RESERVED = "ReadReserved"
#: UV channels the face mask, the highlight UVs and the alpha may be in (Custom HLSL cannot index a
#: channel by a parameter).
MASK_CHANNELS = 4

#: M_AgentVAT's textures, as TEXTURES (its default plays nothing: no offset, normals up), and
#: M_AgentFlipbook's (white).
VAT_TEXTURES = {
    "PositionTex": ((0, 0, 0, 255), False, "TC_HDR", "SAMPLERTYPE_LINEAR_COLOR"),
    "NormalTex": ((0, 0, 255, 255), False, "TC_HDR", "SAMPLERTYPE_LINEAR_COLOR"),
}
FLIPBOOK_TEXTURES = {"Texture": ((255, 255, 255, 255), True, "TC_DEFAULT", "SAMPLERTYPE_COLOR")}
#: M_AgentVAT's scalars and their defaults: a VAT of one frame read at the particle's age
#: (``Frame`` of -1), its index in UV channel 0, lit (``Mask`` 0; 1: unlit white).
VAT_SCALARS = {"FrameCount": 1.0, "Height": 1.0, "RowsPerFrame": 1.0, "Frame": -1.0, "VATUV": 0.0, "Mask": 0.0}
#: M_AgentVAT's vectors: the rows of the matrices taking a texel's offset and normal to the mesh's
#: axes and units (identity by default), and its colour.
VAT_VECTORS = {"OffsetX": (1.0, 0.0, 0.0, 0.0), "OffsetY": (0.0, 1.0, 0.0, 0.0), "OffsetZ": (0.0, 0.0, 1.0, 0.0),
               "NormalX": (1.0, 0.0, 0.0, 0.0), "NormalY": (0.0, 1.0, 0.0, 0.0), "NormalZ": (0.0, 0.0, 1.0, 0.0),
               "Color": (0.8, 0.8, 0.8, 1.0)}

#: The shading. A ``Use…`` input is a static switch's 1 or 0 (``FEATURES``): the compiler drops the
#: branches of those that are 0, their texture reads too. The light direction of a scene without one
#: is ``agent.toon``'s default (toward the light) in Unreal's axes: Blender's (0.4, -0.6, 0.7) with
#: y negated.
_SHADE = """
float3 N = normalize(Parameters.WorldNormal);
float3 V = normalize(Parameters.CameraVector);
float3 L = ResolvedView.DirectionalLightDirection;
// The light's colour with its intensity (lux / pi), as a white lit surface facing it reflects: the
// toon colour then sits at the scene's brightness under any exposure, physical sun or not.
float3 light = ResolvedView.DirectionalLightColor.rgb;
if (dot(L, L) < 1e-8) { L = float3(0.4, 0.6, 0.7); light = float3(1.0, 1.0, 1.0); }
L = normalize(L);
float4 ilm = float4(0.0, 0.5, 0.0, 0.0);
if (UseILM > 0.5) { ilm = Texture2DSample(IlmTex, IlmTexSampler, UV); }
float4 polish = float4(0.0, 0.0, 0.5, 0.5);
if (UsePolish > 0.5) { polish = Texture2DSample(PolishTex, PolishTexSampler, UV); }
float t = ilm.g + (polish.b - 0.5) * 2.0 * RoughBreakup;
float s = max(Softness, 1e-4);
float lit = smoothstep(t - s, t + s, 0.5 * dot(N, L) + 0.5);
if (FaceMask > 0.5)
{
    float3 fwd = normalize(Forward);
    float3 left = normalize(cross(fwd, normalize(Up)));  /* Unreal's axes are mirrored: Blender's cross(up, fwd) */
    float along = dot(L, fwd);
    float across = dot(L, left);
    float theta = atan2(abs(across), along) / PI;
    float2 suv = across > 0.0 ? UV : float2(2.0 * MirrorU - UV.x, UV.y);
    /* Half-float textures are R16F in Unreal: one channel, toon.shade's luma of a grey map */
    float sdf = Texture2DSample(SdfTex, SdfTexSampler, suv).r;
    lit = smoothstep(theta - s, theta + s, sdf);
}
if (UseHairShadow > 0.5) { lit *= Texture2DSample(HairShadowTex, HairShadowTexSampler, UV).r; }
float3 tint = Tint0;
if (UseRamp > 0.5)
{
    int k = (int)clamp(floor(ilm.a * max(RampCount - 1.0, 0.0) + 0.5), 0.0, 3.0);
    tint = k == 0 ? Tint0 : (k == 1 ? Tint1 : (k == 2 ? Tint2 : Tint3));
}
float3 colour = Texture2DSample(BaseTex, BaseTexSampler, UV).rgb * tint;
if (UsePolish > 0.5)
{
    colour = lerp(colour, float3(1.0, 1.0, 1.0), saturate(EdgeWear * polish.r));
    colour = lerp(colour, colour * AOTintColor, saturate(AOTint * polish.g));
    colour *= lerp(GradientBottom, GradientTop, polish.a);
}
float3 shaded = colour * (ShadowTint + (1.0 - ShadowTint) * lit);
if (UseRim > 0.5) { shaded += smoothstep(0.55, 0.75, 1.0 - dot(N, V)) * lit * Rim * colour; }
if (UseILM > 0.5) { shaded += ilm.r * (dot(N, normalize(L + V)) > 1.0 - SpecularSize ? 1.0 : 0.0); }
if (UseHighlight > 0.5) { shaded += Texture2DSample(HighlightTex, HighlightTexSampler, HighlightUV).r * lit; }
return saturate(shaded) * light + Reserved;
"""
#: UV channel ``Channel`` (0 for none: below 0 or past the last one read).
_CHANNEL = """
if (Channel < -0.5) return float2(0.0, 0.0);
if (Channel < 0.5) return UV0;
if (Channel < 1.5) return UV1;
if (Channel < 2.5) return UV2;
if (Channel < 3.5) return UV3;
return float2(0.0, 0.0);
"""
#: The VAT texel of the vertex's frame (``agent.vfx``'s layout, v down as Unreal reads the file):
#: ``Frame``, or with a negative one the frame the particle's age (0..1) reaches.
_VAT_TEXEL = """
float frames = max(FrameCount, 1.0);
float f = Frame >= 0.0 ? floor(Frame) : floor(saturate(Age) * frames);
f = clamp(f, 0.0, frames - 1.0);
return float2(UV.x, UV.y + f * RowsPerFrame / max(Height, 1.0));
"""
#: The texel at ``At`` of ``Tex``, a point-sampled float texture, by the matrix of rows X, Y, Z.
_VAT_READ = """
float3 t = Texture2DSampleLevel(Tex, TexSampler, At, 0.0).rgb;
return float3(dot(X.rgb, t), dot(Y.rgb, t), dot(Z.rgb, t));
"""
_UNIT = "float l = length(N); return l > 1e-6 ? N / l : float3(0.0, 0.0, 1.0);"
_VAT_ALBEDO = "return Color.rgb * (1.0 - Mask);"
_VAT_F0 = "return (0.04 * (1.0 - Mask)).xxx;"
_VAT_EMISSIVE = "return Mask.xxx;"
#: A flipbook cell's straight-alpha colour as Substrate's unlit translucency takes it: the colour
#: times its coverage, and the light let through.
_FLIP_EMISSIVE = "return Rgb.rgb * Color.rgb * saturate(A * ColorA);"
_FLIP_THROUGH = "return (1.0 - saturate(A * ColorA)).xxx;"
#: A value baked into a UV channel's u (the face group's weight, the alpha): ``Channel.x``.
_U = "return Channel.x;"
#: ``Alpha`` (the alpha so far) times the base colour's alpha at ``UV``.
_BASE_ALPHA = "return Alpha * Texture2DSample(BaseTex, BaseTexSampler, UV).a;"
#: Contract parameters M_AgentToon declares without using them (they keep the instance's
#: parameters complete): summed in as 0.
_RESERVED = """
float atlas = Texture2DSampleLevel(AtlasTex, AtlasTexSampler, float2(0.5, 0.5), 0.0).r;
return 0.0 * (Width + Colour.r + DrawOver + FromColour + atlas);
"""
_OUTLINE_OFFSET = "return (2.0 * Normal - 1.0) * Scale * Width;"
_VERTEX_NORMAL_OFFSET = "return Normal * Width;"
_BACK_FACES = "return Sign < 0.0 ? Alpha : 0.0;"

#: M_AgentPostOutline's scalars and colour, by default: a black line from 1-pixel samples.
POST_OUTLINE_SCALARS = {"Width": 1.0, "DepthThreshold": 0.1, "NormalThreshold": 0.8}
POST_OUTLINE_COLOR = (0.0, 0.0, 0.0, 1.0)

#: The scene's depth and normals Sobel-filtered from samples ``Width`` pixels apart: an edge where
#: the depth's gradient, as a fraction of the depth here, passes ``DepthThreshold``, or (on a
#: surface: background pixels have no normal) the normals' gradient passes ``NormalThreshold``.
_POST_OUTLINE = """
float2 uv = GetDefaultSceneTextureUV(Parameters, PPI_SceneDepth);
float2 texel = View.BufferSizeAndInvSize.zw * max(Width, 0.0);
float2 offsets[8] = {float2(-1, -1), float2(0, -1), float2(1, -1), float2(-1, 0), float2(1, 0), float2(-1, 1),
                     float2(0, 1), float2(1, 1)};
float wx[8] = {-1, 0, 1, -2, 2, -1, 0, 1};
float wy[8] = {-1, -2, -1, 0, 0, 1, 2, 1};
float2 gd = float2(0, 0);
float3 gnx = float3(0, 0, 0);
float3 gny = float3(0, 0, 0);
for (int i = 0; i < 8; i++)
{
    float2 at = uv + offsets[i] * texel;
    float d = SceneTextureLookup(at, PPI_SceneDepth, false).r;
    float3 n = SceneTextureLookup(at, PPI_WorldNormal, false).rgb;
    gd += float2(wx[i], wy[i]) * d;
    gnx += wx[i] * n;
    gny += wy[i] * n;
}
float depthEdge = length(gd) / max(Depth.r, 1.0);
float normalEdge = dot(Normal.rgb, Normal.rgb) > 0.25 ? sqrt(dot(gnx, gnx) + dot(gny, gny)) : 0.0;
float edge = (depthEdge > DepthThreshold || normalEdge > NormalThreshold) ? 1.0 : 0.0;
return lerp(Scene.rgb, Ink.rgb, edge);
"""


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def _png(path, rgba, size=4):
    """A ``size``² PNG of one RGBA colour, written with zlib alone."""
    def chunk(tag, data):
        """A PNG chunk: its data's length, ``tag``, ``data`` and the CRC-32 of the two."""
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + bytes(rgba) * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                     + chunk(b"IEND", b""))


def default_textures(table=None, prefix="T_AgentToonDefault_"):
    """``<prefix><name>`` for each texture parameter of ``table`` (default ``TEXTURES``), imported as
    an export's would be."""
    folder = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir())) / "AgentToon"
    folder.mkdir(parents=True, exist_ok=True)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    textures = {}
    for name, (rgba, srgb, compression, _) in (TEXTURES if table is None else table).items():
        asset = prefix + name
        source = folder / (asset + ".png")
        _png(source, rgba)
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", str(source))
        task.set_editor_property("destination_path", FOLDER)
        task.set_editor_property("destination_name", asset)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", False)
        tools.import_asset_tasks([task])
        if not unreal.EditorAssetLibrary.does_asset_exist(f"{FOLDER}/{asset}"):
            raise RuntimeError(f"could not import the default texture {source}")
        texture = unreal.load_asset(f"{FOLDER}/{asset}")
        texture.set_editor_property("compression_settings", getattr(unreal.TextureCompressionSettings, compression))
        texture.set_editor_property("srgb", srgb)
        unreal.EditorAssetLibrary.save_loaded_asset(texture)
        textures[name] = texture
    return textures


def toon_profile():
    """``TP_AgentToon``: a default toon profile (made once; its ramps are edited in the editor)."""
    path = FOLDER + "/" + PROFILE
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.load_asset(path)
    profile = unreal.AssetToolsHelpers.get_asset_tools().create_asset(PROFILE, FOLDER, unreal.ToonProfile,
                                                                     unreal.ToonProfileFactory())
    unreal.EditorAssetLibrary.save_loaded_asset(profile)
    return profile


def empty_material(name):
    """Material ``name`` in FOLDER with no nodes: an existing one is emptied, not replaced."""
    path = FOLDER + "/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        material = unreal.load_asset(path)
        LIBRARY.delete_all_material_expressions(material)
        return material
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, FOLDER, unreal.Material,
                                                                   unreal.MaterialFactoryNew())


class Graph:
    """Nodes of one material, laid out in columns, and connections that fail loudly."""

    def __init__(self, material):
        self.material = material
        self.rows = {}

    def node(self, cls, column, **properties):
        """A new ``cls`` expression in ``column``, a row below the last one there, its ``properties`` set."""
        row = self.rows.get(column, 0)
        self.rows[column] = row + 1
        expression = LIBRARY.create_material_expression(self.material, cls, -400 * column, 160 * row)
        for key, value in properties.items():
            expression.set_editor_property(key, value)
        return expression

    def custom(self, column, description, code, inputs, output="CMOT_FLOAT3"):
        """A Custom HLSL node; ``inputs`` maps its input names to (node, output name)."""
        pins = []
        for name in inputs:
            pin = unreal.CustomInput()
            pin.set_editor_property("input_name", name)
            pins.append(pin)
        node = self.node(unreal.MaterialExpressionCustom, column, description=description, code=code.strip(),
                         output_type=getattr(unreal.CustomMaterialOutputType, output), inputs=pins)
        for name, (source, out) in inputs.items():
            self.connect(source, out, node, name)
        return node

    def connect(self, source, out, target, pin):
        """``source``'s output ``out`` connected to ``target``'s input ``pin``; RuntimeError, naming the
        target's inputs, if Unreal refuses."""
        if not LIBRARY.connect_material_expressions(source, out, target, pin):
            raise RuntimeError(f"cannot connect {source.get_name()}.{out!r} to {target.get_name()}.{pin!r} "
                               f"(its inputs: {LIBRARY.get_material_expression_input_names(target)})")

    def output(self, source, out, prop):
        """``source``'s output ``out`` connected to the material's ``prop`` (a ``MaterialProperty`` name);
        RuntimeError if Unreal refuses."""
        if not LIBRARY.connect_material_property(source, out, getattr(unreal.MaterialProperty, prop)):
            raise RuntimeError(f"cannot connect {source.get_name()}.{out!r} to the material's {prop}")

    def switch(self, column, name, on, off):
        """Static switch parameter ``name``: (node, output) ``on`` when set, else ``off``."""
        node = self.node(unreal.MaterialExpressionStaticSwitchParameter, column, parameter_name=name,
                         default_value=FLAGS.get(name, False))
        self.connect(on[0], on[1], node, "True")
        self.connect(off[0], off[1], node, "False")
        return node

    def constant(self, column, value):
        """A constant ``value`` in ``column``."""
        return self.node(unreal.MaterialExpressionConstant, column, r=value)

    def scalar(self, column, name):
        """Scalar parameter ``name`` in ``column``, its default from ``SCALARS``."""
        return self.node(unreal.MaterialExpressionScalarParameter, column, parameter_name=name,
                         default_value=SCALARS[name])

    def vector(self, column, name):
        """Vector parameter ``name`` in ``column``, its default from ``VECTORS``."""
        return self.node(unreal.MaterialExpressionVectorParameter, column, parameter_name=name,
                         default_value=unreal.LinearColor(*VECTORS[name]))


def usages(material):
    """``material`` flagged for skeletal meshes, morph targets, clothing and static lighting (module notes)."""
    for usage in ("MATUSAGE_SKELETAL_MESH", "MATUSAGE_MORPH_TARGETS", "MATUSAGE_CLOTHING", "MATUSAGE_STATIC_LIGHTING"):
        LIBRARY.set_material_usage(material, getattr(unreal.MaterialUsage, usage))


def uv_channels(g, column):
    """``channel(scalar, what)``: a Custom HLSL node giving UV channel ``scalar`` of 0 to
    MASK_CHANNELS - 1 (0, 0 for -1), from one set of texture coordinate nodes."""
    uvs = {f"UV{i}": (g.node(unreal.MaterialExpressionTextureCoordinate, column + 1, coordinate_index=i), "")
           for i in range(MASK_CHANNELS)}

    def channel(scalar, what):
        """A Custom HLSL node giving UV channel ``scalar`` (``what``, in its description) of the texture
        coordinate nodes made once."""
        return g.custom(column, f"UV channel ({what})", _CHANNEL, dict(uvs, Channel=(scalar, "")),
                        output="CMOT_FLOAT2")
    return channel


def build_toon(textures, profile, asset=TOON, unlit=False):
    """M_AgentToon (module notes), its graph made anew, as the material ``asset``: ``textures`` its texture
    parameters' defaults, ``profile`` its ToonProfile's. ``unlit``: the shading goes to a Substrate Unlit BSDF instead of the
    Toon BSDF, which adds nothing to it (its base colour and specular are black) but the surface's
    normals in the scene's buffers and the cost of being lit (``toon_variants.py``)."""
    material = empty_material(asset)
    material.set_editor_property("two_sided", True)  # back faces shade from the side seen, as toon.shade's
    usages(material)
    g = Graph(material)
    tex = {}
    for name, (_, _, _, sampler) in TEXTURES.items():
        tex[name] = g.node(unreal.MaterialExpressionTextureObjectParameter, 4, parameter_name=name,
                           texture=textures[name], sampler_type=getattr(unreal.MaterialSamplerType, sampler))
    scalar = {name: g.scalar(4, name) for name in SCALARS}
    vector = {name: g.vector(4, name) for name in VECTORS}
    local = {}
    for name in ("FaceForward", "FaceUp"):  # the mesh's own axes, turned with the actor
        local[name] = g.node(unreal.MaterialExpressionTransform, 3,
                             transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
                             transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
        g.connect(vector[name], "", local[name], "")
    channel = uv_channels(g, 4)
    mask = g.custom(3, "AgentToon face mask", _U, {"Channel": (channel(scalar["FaceMaskUV"], "face mask"), "")},
                    output="CMOT_FLOAT1")
    face = g.switch(2, "FaceSDF", (mask, ""), (g.constant(3, 0.0), ""))
    one, zero = g.constant(3, 1.0), g.constant(3, 0.0)
    alpha = g.custom(3, "AgentToon alpha", _U, {"Channel": (channel(scalar["AlphaUV"], "alpha"), "")},
                     output="CMOT_FLOAT1")
    from_attribute = g.switch(2, "AlphaFromAttribute", (alpha, ""), (one, ""))
    based = g.custom(2, "AgentToon base colour alpha", _BASE_ALPHA, {
        "Alpha": (from_attribute, ""), "BaseTex": (tex["BaseColor"], ""),
        "UV": (g.node(unreal.MaterialExpressionTextureCoordinate, 3, coordinate_index=0), "")}, output="CMOT_FLOAT1")
    g.output(g.switch(1, "AlphaFromBaseColor", (based, ""), (from_attribute, "")), "", "MP_OPACITY_MASK")
    declared = g.custom(3, "AgentToon reserved", _RESERVED, {
        "Width": (scalar["OutlineWidth"], ""), "Colour": (vector["OutlineColor"], ""),
        "DrawOver": (g.switch(3, "DrawOverHair", (one, ""), (zero, "")), ""),
        "FromColour": (g.switch(3, "OutlineFromVertexColor", (one, ""), (zero, "")), ""),
        "AtlasTex": (tex["ExpressionAtlas"], "")}, output="CMOT_FLOAT1")
    reserved = g.switch(2, RESERVED, (declared, ""), (zero, ""))
    base_uv = g.node(unreal.MaterialExpressionTextureCoordinate, 2, coordinate_index=0)
    uses = {feature: (g.switch(2, feature, (one, ""), (zero, "")), "") for feature in FEATURES}
    # Behind the switch too: a UV channel read is an interpolator, whatever the shading does with it.
    highlight_uv = g.switch(2, "UseHighlight", (channel(scalar["HighlightUV"], "highlight"), ""), (base_uv, ""))
    shade = g.custom(1, "AgentToon shade (agent.toon.shade)", _SHADE, {
        "BaseTex": (tex["BaseColor"], ""), "IlmTex": (tex["ILM"], ""), "SdfTex": (tex["SDF"], ""),
        "HighlightTex": (tex["Highlight"], ""), "HairShadowTex": (tex["HairShadow"], ""),
        "HighlightUV": (highlight_uv, ""), "UV": (base_uv, ""),
        "FaceMask": (face, ""), "Softness": (scalar["ShadowSoftness"], ""),
        "SpecularSize": (scalar["SpecularSize"], ""), "Rim": (scalar["Rim"], ""),
        "RampCount": (scalar["RampCount"], ""), "MirrorU": (scalar["SDFMirrorU"], ""),
        "ShadowTint": (vector["ShadowTint"], ""), "Tint0": (vector["RampTint0"], ""),
        "Tint1": (vector["RampTint1"], ""), "Tint2": (vector["RampTint2"], ""), "Tint3": (vector["RampTint3"], ""),
        "Forward": (local["FaceForward"], ""), "Up": (local["FaceUp"], ""), "Reserved": (reserved, ""),
        "PolishTex": (tex["PolishMask"], ""), "EdgeWear": (scalar["EdgeWear"], ""), "AOTint": (scalar["AOTint"], ""),
        "AOTintColor": (vector["AOTintColor"], ""), "RoughBreakup": (scalar["RoughBreakup"], ""),
        "GradientTop": (scalar["GradientTop"], ""), "GradientBottom": (scalar["GradientBottom"], ""), **uses})
    if unlit:
        bsdf = g.node(unreal.MaterialExpressionSubstrateUnlitBSDF, 0)
        g.connect(shade, "", bsdf, "EmissiveColor")
        g.output(bsdf, "", "MP_FRONT_MATERIAL")
        return material
    bsdf = g.node(unreal.MaterialExpressionSubstrateToonBSDF, 0)
    report(step="pins", node="SubstrateToonBSDF", inputs=list(LIBRARY.get_material_expression_input_names(bsdf)),
           types=[int(t) for t in LIBRARY.get_material_expression_input_types(bsdf)])
    black = g.constant(1, 0.0)
    for pin in ("BaseColor", "Metallic", "Specular"):
        g.connect(black, "", bsdf, pin)
    g.connect(shade, "", bsdf, "EmissiveColor")
    profile_node = g.node(unreal.MaterialExpressionSubstrateToonProfileParameter, 1, parameter_name="ToonProfile",
                          toon_profile=profile)
    g.connect(profile_node, "", bsdf, "ToonProfile")
    g.output(bsdf, "", "MP_FRONT_MATERIAL")
    return material


def build_outline(textures):
    """M_AgentOutline (module notes), its graph made anew: the inverted hull as a masked, unlit
    overlay, the BaseColor of ``textures`` its BaseColor's default."""
    material = empty_material(OUTLINE)
    material.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    material.set_editor_property("two_sided", True)
    material.set_editor_property("opacity_mask_clip_value", 0.5)
    usages(material)
    g = Graph(material)
    width, colour = g.scalar(3, "OutlineWidth"), g.vector(1, "OutlineColor")
    vertex = g.node(unreal.MaterialExpressionVertexColor, 3)
    tangent = g.custom(2, "AgentOutline offset (tangent space)", _OUTLINE_OFFSET,
                       {"Normal": (vertex, ""), "Scale": (vertex, "A"), "Width": (width, "")})
    world = g.node(unreal.MaterialExpressionTransform, 1,
                   transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_TANGENT,
                   transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
    g.connect(tangent, "", world, "")
    fallback = g.custom(1, "AgentOutline offset (vertex normal)", _VERTEX_NORMAL_OFFSET,
                        {"Normal": (g.node(unreal.MaterialExpressionVertexNormalWS, 2), ""), "Width": (width, "")})
    offset = g.switch(0, "OutlineFromVertexColor", (world, ""), (fallback, ""))
    g.output(offset, "", "MP_WORLD_POSITION_OFFSET")
    channel = uv_channels(g, 3)
    alpha = g.custom(2, "AgentOutline alpha", _U, {"Channel": (channel(g.scalar(4, "AlphaUV"), "alpha"), "")},
                     output="CMOT_FLOAT1")
    keep = g.switch(2, "AlphaFromAttribute", (alpha, ""), (g.constant(3, 1.0), ""))
    base = g.node(unreal.MaterialExpressionTextureObjectParameter, 4, parameter_name="BaseColor",
                  texture=textures["BaseColor"],
                  sampler_type=getattr(unreal.MaterialSamplerType, TEXTURES["BaseColor"][3]))
    based = g.custom(2, "AgentOutline base colour alpha", _BASE_ALPHA, {
        "Alpha": (keep, ""), "BaseTex": (base, ""),
        "UV": (g.node(unreal.MaterialExpressionTextureCoordinate, 3, coordinate_index=0), "")}, output="CMOT_FLOAT1")
    cut = g.switch(2, "AlphaFromBaseColor", (based, ""), (keep, ""))
    back = g.custom(1, "AgentOutline back faces", _BACK_FACES,
                    {"Sign": (g.node(unreal.MaterialExpressionTwoSidedSign, 2), ""), "Alpha": (cut, "")},
                    output="CMOT_FLOAT1")
    g.output(back, "", "MP_OPACITY_MASK")
    unlit = g.node(unreal.MaterialExpressionSubstrateUnlitBSDF, 0)
    g.connect(colour, "", unlit, "EmissiveColor")
    g.output(unlit, "", "MP_FRONT_MATERIAL")
    return material


def build_mask():
    """M_AgentMask (module notes), its graph made anew: unlit emissive white, two-sided."""
    material = empty_material(MASK)
    material.set_editor_property("two_sided", True)
    usages(material)
    g = Graph(material)
    white = g.node(unreal.MaterialExpressionConstant3Vector, 1, constant=unreal.LinearColor(1.0, 1.0, 1.0, 1.0))
    unlit = g.node(unreal.MaterialExpressionSubstrateUnlitBSDF, 0)
    g.connect(white, "", unlit, "EmissiveColor")
    g.output(unlit, "", "MP_FRONT_MATERIAL")
    return material


def build_vat(textures):
    """M_AgentVAT (module notes): a VAT mesh's vertices moved and turned, in the vertex shader, as its
    textures say for the particle's frame."""
    material = empty_material(VAT)
    material.set_editor_property("two_sided", True)
    material.set_editor_property("tangent_space_normal", False)
    LIBRARY.set_material_usage(material, unreal.MaterialUsage.MATUSAGE_NIAGARA_MESH_PARTICLES)
    g = Graph(material)
    tex = {name: g.node(unreal.MaterialExpressionTextureObjectParameter, 4, parameter_name=name, texture=textures[name],
                        sampler_type=getattr(unreal.MaterialSamplerType, VAT_TEXTURES[name][3]))
           for name in VAT_TEXTURES}
    scalar = {name: g.node(unreal.MaterialExpressionScalarParameter, 4, parameter_name=name, default_value=value)
              for name, value in VAT_SCALARS.items()}
    vector = {name: g.node(unreal.MaterialExpressionVectorParameter, 4, parameter_name=name,
                           default_value=unreal.LinearColor(*value)) for name, value in VAT_VECTORS.items()}
    channel = uv_channels(g, 4)
    texel = g.custom(3, "AgentVAT texel", _VAT_TEXEL, {
        "UV": (channel(scalar["VATUV"], "VAT index"), ""), "Age": (g.node(unreal.MaterialExpressionParticleRelativeTime, 4), ""),
        "Frame": (scalar["Frame"], ""), "FrameCount": (scalar["FrameCount"], ""),
        "RowsPerFrame": (scalar["RowsPerFrame"], ""), "Height": (scalar["Height"], "")}, output="CMOT_FLOAT2")

    def world(source, column):
        """A Transform node in ``column`` taking ``source`` from the mesh's local space to the world's."""
        node = g.node(unreal.MaterialExpressionTransform, column,
                      transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
                      transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
        g.connect(source, "", node, "")
        return node

    offset = g.custom(2, "AgentVAT offset", _VAT_READ, {"Tex": (tex["PositionTex"], ""), "At": (texel, ""),
                                                         "X": (vector["OffsetX"], ""), "Y": (vector["OffsetY"], ""),
                                                         "Z": (vector["OffsetZ"], "")})
    g.output(world(offset, 1), "", "MP_WORLD_POSITION_OFFSET")
    normal = g.custom(2, "AgentVAT normal", _VAT_READ, {"Tex": (tex["NormalTex"], ""), "At": (texel, ""),
                                                         "X": (vector["NormalX"], ""), "Y": (vector["NormalY"], ""),
                                                         "Z": (vector["NormalZ"], "")})
    carried = g.node(unreal.MaterialExpressionVertexInterpolator, 1)  # read per vertex, shaded per pixel
    g.connect(world(normal, 2), "", carried, "")
    unit = g.custom(1, "AgentVAT unit normal", _UNIT, {"N": (carried, "")})
    mask = scalar["Mask"]
    slab = g.node(unreal.MaterialExpressionSubstrateSlabBSDF, 0)
    report(step="pins", node="SubstrateSlabBSDF", inputs=list(LIBRARY.get_material_expression_input_names(slab)))
    g.connect(g.custom(1, "AgentVAT albedo", _VAT_ALBEDO, {"Color": (vector["Color"], ""), "Mask": (mask, "")}), "",
              slab, "Diffuse Albedo")
    g.connect(g.custom(1, "AgentVAT F0", _VAT_F0, {"Mask": (mask, "")}), "", slab, "F0")
    g.connect(g.custom(1, "AgentVAT emissive", _VAT_EMISSIVE, {"Mask": (mask, "")}), "", slab, "Emissive Color")
    g.connect(unit, "", slab, "Normal")
    g.output(slab, "", "MP_FRONT_MATERIAL")
    return material


def build_flipbook(textures):
    """M_AgentFlipbook (module notes): a sprite sheet's cell for the particle's sub-image, unlit
    and translucent, times the particle's colour."""
    material = empty_material(FLIPBOOK)
    material.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    LIBRARY.set_material_usage(material, unreal.MaterialUsage.MATUSAGE_NIAGARA_SPRITES)
    g = Graph(material)
    cell = g.node(unreal.MaterialExpressionTextureSampleParameterSubUV, 2, parameter_name="Texture",
                  texture=textures["Texture"], blend=False,
                  sampler_type=getattr(unreal.MaterialSamplerType, FLIPBOOK_TEXTURES["Texture"][3]))
    colour = g.node(unreal.MaterialExpressionParticleColor, 2)
    pins = {"Rgb": (cell, "RGB"), "A": (cell, "A"), "Color": (colour, ""), "ColorA": (colour, "A")}
    unlit = g.node(unreal.MaterialExpressionSubstrateUnlitBSDF, 0)
    g.connect(g.custom(1, "AgentFlipbook colour", _FLIP_EMISSIVE, pins), "", unlit, "EmissiveColor")
    g.connect(g.custom(1, "AgentFlipbook transmittance", _FLIP_THROUGH, pins), "", unlit, "TransmittanceColor")
    g.output(unlit, "", "MP_FRONT_MATERIAL")
    return material


def build_post_outline():
    """M_AgentPostOutline (module notes): a post-process material after tonemapping, the scene's
    colour with ``Color`` drawn where the Sobel of its depth or normals finds an edge."""
    material = empty_material(POST_OUTLINE)
    material.set_editor_property("material_domain", unreal.MaterialDomain.MD_POST_PROCESS)
    material.set_editor_property("blendable_location", unreal.BlendableLocation.BL_SCENE_COLOR_AFTER_TONEMAPPING)
    g = Graph(material)
    scalars = {name: g.node(unreal.MaterialExpressionScalarParameter, 2, parameter_name=name, default_value=value)
               for name, value in POST_OUTLINE_SCALARS.items()}
    ink = g.node(unreal.MaterialExpressionVectorParameter, 2, parameter_name="Color",
                 default_value=unreal.LinearColor(*POST_OUTLINE_COLOR))

    def scene(texture):
        """A Scene Texture node in column 2 reading ``texture`` (a ``SceneTextureId`` name)."""
        return g.node(unreal.MaterialExpressionSceneTexture, 2, scene_texture_id=getattr(unreal.SceneTextureId, texture))

    # The scene textures go in as inputs (the centre's), so the shader binds them for the lookups.
    outlined = g.custom(1, "AgentPostOutline (Sobel of depth and normals)", _POST_OUTLINE, {
        "Scene": (scene("PPI_POST_PROCESS_INPUT0"), "Color"), "Depth": (scene("PPI_SCENE_DEPTH"), "Color"),
        "Normal": (scene("PPI_WORLD_NORMAL"), "Color"), "Width": (scalars["Width"], ""), "Ink": (ink, ""),
        "DepthThreshold": (scalars["DepthThreshold"], ""), "NormalThreshold": (scalars["NormalThreshold"], "")})
    post = g.node(unreal.MaterialExpressionSubstratePostProcess, 0)
    g.connect(outlined, "", post, "Color")
    g.output(post, "", "MP_FRONT_MATERIAL")
    return material


#: The metadata tag each master is stamped with: this file's digest (the first 16 hex digits of its
#: SHA-256), by which ``gym_ue.stale_masters`` tells a master built by an older one.
BUILDER_TAG = "BlenderAgentBuilder"
BUILDER_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def compile_and_save(material):
    """``material`` recompiled, its errors logged and reported with its parameter names and pixel
    shader instruction count, stamped with ``BUILDER_DIGEST`` and saved: whether it compiled
    with no error."""
    errors = [str(e) for e in LIBRARY.recompile_material(material)]
    for error in errors:
        unreal.log_error(f"{material.get_name()}: {error}")
    names = {kind: sorted(str(n) for n in getattr(LIBRARY, f"get_{kind}_parameter_names")(material))
             for kind in ("scalar", "vector", "texture", "static_switch")}
    stats = LIBRARY.get_statistics(material)
    report(step="material", name=material.get_name(), path=material.get_path_name(), errors=errors,
           parameters=names, pixel_instructions=int(stats.get_editor_property("num_pixel_shader_instructions")))
    unreal.EditorAssetLibrary.set_metadata_tag(material, BUILDER_TAG, BUILDER_DIGEST)
    unreal.EditorAssetLibrary.save_loaded_asset(material)
    return not errors


def main():
    """Every master built (their default textures and the toon profile first), compiled and saved;
    the ``done`` step reported, ``ok`` only when each compiled with no error."""
    textures = default_textures()
    profile = toon_profile()
    ok = compile_and_save(build_toon(textures, profile))
    ok = compile_and_save(build_outline(textures)) and ok
    ok = compile_and_save(build_mask()) and ok
    ok = compile_and_save(build_vat(default_textures(VAT_TEXTURES, "T_AgentVATDefault_"))) and ok
    ok = compile_and_save(build_flipbook(default_textures(FLIPBOOK_TEXTURES, "T_AgentFlipbookDefault_"))) and ok
    ok = compile_and_save(build_post_outline()) and ok
    report(step="done", ok=ok)


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"build_toon_master failed: {type(ex).__name__}: {ex}")
    report(step="done", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
