/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Exact Euclidean distance transform on a pixel grid, shared by `distance_transform` and the UV
 * rasterizer's padding.
 */

#pragma once

#include "BLI_span.hh"

namespace blender::agent {

/**
 * Exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher, linear time) of a
 * row-major \a width x \a height grid: for every pixel, the squared distance in pixels to the
 * nearest pixel whose \a is_feature is true, and that pixel's index. Pixels with no feature
 * anywhere get infinity and -1. Multi-threaded; deterministic.
 *
 * \param r_nearest: May be empty when the nearest feature is not needed.
 */
void distance_transform_squared(Span<bool> is_feature,
                                int width,
                                int height,
                                MutableSpan<float> r_dist_sq,
                                MutableSpan<int> r_nearest);

}  // namespace blender::agent
