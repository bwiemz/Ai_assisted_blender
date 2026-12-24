# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The ComfyUI graph that turns pictures into a textured model with Pixal3D (stdlib only).

It is ComfyUI's own template for the model (``3d_pixal3d_trellis2_image_to_model``, and
``3d_pixal3d_multi_views`` for more than one view), node for node and with its sampling values,
less what only a person at ComfyUI's window looks at (previews, the painted copy of the mesh) and
the ambient occlusion map, which Blender's materials do not use and ``agent.texture`` bakes when an
export needs it:

1. the subject is cut out of each picture (by its own transparency, or BiRefNet) and cropped;
2. one picture's field of view is measured (MoGe), several are taken as a turnaround's (20 degrees);
3. Pixal3D samples a coarse structure, a shape, that shape finer, then its materials;
4. the mesh is made one closed skin, simplified, unwrapped, and its materials and the detail lost
   to simplifying baked to textures; the model is saved as a GLB.
"""

from __future__ import annotations

__all__ = ("PARTS", "QUALITIES", "STAGES", "VIEWS", "Quality", "build", "progress")

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The sides a picture can show, in the order the model takes them.
VIEWS = ("front", "left", "back", "right")


@dataclass(frozen=True)
class Quality:
    """How finely a model is made: voxels along the finest shape and along the closed skin, the
    most triangles, and the textures' size in pixels."""

    detail: int
    skin: int
    faces: int
    texture: int


#: ``STANDARD`` is the template's own values; ``DRAFT`` the model's coarser stage, for a quick look.
QUALITIES: Mapping[str, Quality] = {
    "DRAFT": Quality(detail=1024, skin=512, faces=200_000, texture=2048),
    "STANDARD": Quality(detail=1536, skin=768, faces=700_000, texture=4096),
}

#: The model files each kind of request needs, by their names in ``models.json``.
PARTS: Mapping[str, tuple[str, ...]] = {
    "single": ("pixal3d", "image_encoder", "shape_vae", "texture_vae", "cutout", "camera"),
    "views": ("pixal3d_views", "image_encoder", "shape_vae", "texture_vae", "cutout"),
}

#: What is happening, in order: ``(key, said, share)``. The shares are of a run's time, a first
#: guess from the model's published timings; ``progress`` uses measured ones once there are any.
STAGES: tuple[tuple[str, str, float], ...] = (
    ("cutout", "Cutting out the subject", 3.0),
    ("read", "Reading the picture", 6.0),
    ("structure", "Working out the overall form", 10.0),
    ("shape", "Shaping it", 12.0),
    ("detail", "Adding fine detail", 28.0),
    ("materials", "Making its materials", 16.0),
    ("skin", "Closing the surface", 8.0),
    ("simplify", "Simplifying the mesh", 4.0),
    ("unwrap", "Unwrapping it", 4.0),
    ("bake", "Baking its textures", 7.0),
    ("save", "Saving the model", 2.0),
)

_FILES = {
    "pixal3d": "pixal3d_int8_convrot.safetensors",
    "pixal3d_views": "pixal3d_multiview_int8_convrot.safetensors",
    "image_encoder": "dino_v3_L_naf_fp32.safetensors",
    "shape_vae": "trellis_2_shape_vae_bf16.safetensors",
    "texture_vae": "trellis_2_texture_vae_bf16.safetensors",
    "cutout": "birefnet.safetensors",
    "camera": "moge_2_vitl_normal_fp16.safetensors",
}


class _Graph:
    """Nodes in ComfyUI's API format, each remembered with the stage it belongs to."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.stages: dict[str, str] = {}

    def add(self, stage: str, name: str, kind: str, **inputs: Any) -> str:
        """Add node ``name``; an input that is a node's name or ``(name, output)`` is a link."""
        self.nodes[name] = {"class_type": kind, "inputs": inputs}
        self.stages[name] = stage
        return name


def _out(node: str, output: int = 0) -> list[Any]:
    return [node, output]


def _sampler(graph: _Graph, stage: str, name: str, *, model: str, given: str, seed: int, steps: int, cfg: float,
             scheduler: str, latent: list[Any]) -> str:
    return graph.add(stage, name, "KSampler", model=_out(model), positive=_out(given, 0), negative=_out(given, 1),
                     latent_image=latent, seed=seed, steps=steps, cfg=cfg, sampler_name="euler",
                     scheduler=scheduler, denoise=1.0)


def _pictures(graph: _Graph, pictures: Mapping[str, str], cut_out: Mapping[str, bool]) -> dict[str, list[Any]]:
    """Each picture's subject on black, cropped square with a margin."""
    if not all(cut_out[view] for view in pictures):
        _ = graph.add("cutout", "cutout_model", "LoadBackgroundRemovalModel", bg_removal_name=_FILES["cutout"])
    cropped: dict[str, list[Any]] = {}
    for view, file in pictures.items():
        picture = graph.add("cutout", f"picture_{view}", "LoadImage", image=file)
        if cut_out[view]:  # the loader's mask is what is transparent: the subject is the rest
            mask = graph.add("cutout", f"mask_{view}", "InvertMask", mask=_out(picture, 1))
        else:
            mask = graph.add("cutout", f"mask_{view}", "RemoveBackground", bg_removal_model=_out("cutout_model"),
                             image=_out(picture))
        cropped[view] = _out(graph.add("cutout", f"crop_{view}", "ImageCropToMask", images=_out(picture),
                                       masks=_out(mask), width=1024, height=1024, pad_factor=1.1, grow_mask=0,
                                       background="#000000"))
    return cropped


def _conditioning(graph: _Graph, cropped: Mapping[str, list[Any]]) -> None:
    """The ``given`` node: what the model is given of the pictures."""
    encoder = graph.add("read", "encoder", "CLIPVisionLoader", clip_name=_FILES["image_encoder"])
    if len(cropped) > 1:
        _ = graph.add("read", "given", "Pixal3DMultiViewConditioning", clip_vision_model=_out(encoder), fov=20.0,
                      **cropped)
        return
    (picture,) = cropped.values()
    camera = graph.add("read", "camera_model", "LoadMoGeModel", model_name=_FILES["camera"])
    geometry = graph.add("read", "camera_geometry", "MoGeInference", moge_model=_out(camera), image=picture,
                         resolution_level=9, fov_x_degrees=0.0, batch_size=4, force_projection=True, apply_mask=True,
                         refine_steps=3)
    view = graph.add("read", "camera_fov", "MoGeGeometryToFOV", moge_geometry=_out(geometry), axis="horizontal",
                     unit="degrees")
    _ = graph.add("read", "given", "Pixal3DConditioning", clip_vision_model=_out(encoder), image=picture,
                  camera_angle_x=_out(view))


def _sample(graph: _Graph, detail: int, seed: int, views: bool) -> None:
    """The model's four samplings: ``detail_shape`` (the mesh) and ``materials`` (its colours)."""
    model = graph.add("structure", "model", "UNETLoader", weight_dtype="default",
                      unet_name=_FILES["pixal3d_views" if views else "pixal3d"])
    shape_vae = graph.add("structure", "shape_vae", "VAELoader", vae_name=_FILES["shape_vae"])

    # Guidance only in the early steps, and rescaled: the model's own pipeline, says the template.
    early = graph.add("structure", "structure_cfg", "CFGOverride", model=_out(model), cfg=1.0, start_percent=0.667,
                      end_percent=1.0)
    early = graph.add("structure", "structure_rescale", "RescaleCFG", model=_out(early), multiplier=0.7)
    early = graph.add("structure", "structure_model", "ModelSamplingSD3", model=_out(early), shift=5.0)
    later = graph.add("shape", "shape_cfg", "CFGOverride", model=_out(model), cfg=1.0, start_percent=0.769,
                      end_percent=1.0)
    later = graph.add("shape", "shape_model", "RescaleCFG", model=_out(later), multiplier=0.5)

    empty = graph.add("structure", "structure_start", "EmptyTrellis2LatentStructure", batch_size=1)
    found = _sampler(graph, "structure", "structure", model=early, given="given", seed=seed, steps=12, cfg=7.5,
                     scheduler="normal", latent=_out(empty))
    voxels = graph.add("structure", "structure_voxels", "VaeDecodeStructureTrellis2", samples=_out(found),
                       vae=_out(shape_vae), resolution="32")

    stage = graph.add("shape", "shape_stage", "Trellis2ShapeStage", positive=_out("given", 0),
                      negative=_out("given", 1), voxel=_out(voxels))
    found = _sampler(graph, "shape", "shape", model=later, given=stage, seed=seed + 1, steps=20, cfg=7.5,
                     scheduler="normal", latent=_out(stage, 2))
    finer = graph.add("detail", "detail_stage", "Trellis2UpsampleStage", positive=_out(stage, 0),
                      negative=_out(stage, 1), shape_latent=_out(found), vae=_out(shape_vae),
                      target_resolution=detail)
    found = _sampler(graph, "detail", "detail", model=later, given=finer, seed=seed + 1, steps=12, cfg=7.5,
                     scheduler="simple", latent=_out(finer, 2))
    _ = graph.add("detail", "detail_shape", "VaeDecodeShapeTrellis", samples=_out(found), vae=_out(shape_vae))

    stage = graph.add("materials", "materials_stage", "Trellis2TextureStage", positive=_out(finer, 0),
                      negative=_out(finer, 1), shape_latent=_out(found))
    found = _sampler(graph, "materials", "materials_sample", model=model, given=stage, seed=seed + 2, steps=12,
                     cfg=1.0, scheduler="normal", latent=_out(stage, 2))
    texture_vae = graph.add("materials", "texture_vae", "VAELoader", vae_name=_FILES["texture_vae"])
    _ = graph.add("materials", "materials", "VaeDecodeTextureTrellis", samples=_out(found), vae=_out(texture_vae),
                  shape_subdivides=_out("detail_shape", 1))


def finish(graph: _Graph, *, mesh: list[Any], colors: list[Any], skin: int, faces: int, texture: int,
           prefix: str) -> None:
    """From the sampled ``mesh`` and voxel ``colors`` to the saved GLB."""
    # The dynamic combo's own inputs are named with its name before a dot.
    closed = graph.add("skin", "closed", "RemeshMesh", mesh=mesh, resolution=skin, sign_mode="solid", band=1.0,
                       project_back=0.0, fix_poles=False, smooth_iters=20, drop_small_components=0.01,
                       precluster_max_verts=20_000_000, **{"sign_mode.fill": 20.0, "sign_mode.qef": False})
    simple = graph.add("simplify", "simple", "DecimateMesh", mesh=_out(closed), target_face_count=faces,
                       placement_mode="midpoint")
    smooth = graph.add("simplify", "smooth", "MeshSmoothNormals", mesh=_out(simple), crease_angle=180.0)
    flat = graph.add("unwrap", "unwrapped", "UnwrapMesh", mesh=_out(smooth), segmenter="pec", resolution=texture,
                     padding=1, weld_distance=0.0002)
    colour = graph.add("bake", "colours", "BakeTextureFromVoxel", mesh=_out(flat), voxel_colors=colors,
                       texture_size=texture, reference_mesh=mesh)
    normal = graph.add("bake", "normals", "BakeNormalMapFromMesh", low_poly=_out(flat), high_poly=_out(closed),
                       resolution=min(texture, 2048), cage_distance=0.05, ignore_backfaces=True)
    dressed = graph.add("bake", "textured", "ApplyTextureToMesh", mesh=_out(flat), base_color=_out(colour, 0),
                        metallic=_out(colour, 1), roughness=_out(colour, 2), normal_map=_out(normal))
    shaded = graph.add("bake", "shaded", "MeshSmoothNormals", mesh=_out(dressed), crease_angle=180.0)
    _ = graph.add("save", "saved", "SaveGLB", mesh=_out(shaded), filename_prefix=prefix)


def build(pictures: Mapping[str, str], *, cut_out: Mapping[str, bool], quality: str = "STANDARD", seed: int = 0,
          faces: int | None = None, prefix: str = "model") -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """
    The graph for ``pictures``.

    :param pictures: Files in ComfyUI's input folder, by the side each shows (``VIEWS``).
    :param cut_out: By side, whether the picture's own transparency already cuts the subject out.
    :param quality: One of ``QUALITIES``.
    :param seed: Another seed makes another model of the same pictures.
    :param faces: The most triangles; None for the quality's own.
    :param prefix: Where in ComfyUI's output folder the GLB goes.
    :returns: The graph in ComfyUI's API format, and each node's stage (a key of ``STAGES``).
    """
    chosen = QUALITIES[quality]
    ordered = {view: pictures[view] for view in VIEWS if view in pictures}
    if not ordered or len(ordered) != len(pictures):
        raise ValueError(f"pictures must be one or more of {', '.join(VIEWS)}, not {sorted(pictures)}")
    graph = _Graph()
    _conditioning(graph, _pictures(graph, ordered, cut_out))
    _sample(graph, chosen.detail, seed, views=len(ordered) > 1)
    finish(graph, mesh=_out("detail_shape"), colors=_out("materials"), skin=chosen.skin,
           faces=chosen.faces if faces is None else faces, texture=chosen.texture, prefix=prefix)
    return graph.nodes, graph.stages


def progress(stage: str, within: float, shares: Mapping[str, float] | None = None) -> float:
    """
    How far a run is, from 0 to 1.

    :param stage: The stage it is in (a key of ``STAGES``).
    :param within: How far it is through that stage, 0 to 1.
    :param shares: Seconds each stage took in an earlier run; None for ``STAGES``' own shares.
    """
    weights = {key: max(0.0, shares.get(key, 0.0) if shares else share) for key, _said, share in STAGES}
    total = sum(weights.values()) or 1.0
    done = 0.0
    for key, weight in weights.items():
        if key == stage:
            return min(1.0, (done + weight * min(1.0, max(0.0, within))) / total)
        done += weight
    raise ValueError(f"no stage {stage!r}")
