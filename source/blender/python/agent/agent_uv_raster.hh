/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * UV-space rasterization shared by texture-space bakes (`uv_rasterize`, `bake_mesh_maps`).
 * Images are row-major, bottom row first; texels are sampled at their centres.
 */

#pragma once

#include <cstdint>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender::agent {

/** Largest image accepted: 16384 x 16384 pixels. */
inline constexpr int64_t MAX_IMAGE_PIXELS = int64_t(1) << 28;

/**
 * For each texel of a \a width x \a height image, the UV triangle covering its centre,
 * `((x + 0.5) / width, (y + 0.5) / height)`, and the centre's barycentric weights in it, or -1
 * where no triangle covers it. Where UVs overlap, the triangle of the face with the highest
 * \a face_priority wins (finite values; empty: all equal), then the last in index order, so every
 * run gives the same result. Centres on an edge shared by two triangles belong to both (no
 * gaps). Triangles with a non-finite UV or no area are skipped, as are those of faces whose
 * \a face_mask is 0 (an empty mask skips none). Multi-threaded.
 */
void rasterize_uv_tris(Span<float2> uvs,
                       Span<int3> tris,
                       Span<int> tri_faces,
                       Span<uint8_t> face_mask,
                       Span<float> face_priority,
                       int width,
                       int height,
                       MutableSpan<int> r_tri,
                       MutableSpan<float3> r_weights);

/**
 * Give each texel that is not \a covered, within \a padding pixels (Euclidean) of a covered
 * one, the \a channels values of the nearest covered texel.
 */
void pad_texels(Span<bool> covered,
                int width,
                int height,
                int padding,
                int channels,
                MutableSpan<float> image);

}  // namespace blender::agent
