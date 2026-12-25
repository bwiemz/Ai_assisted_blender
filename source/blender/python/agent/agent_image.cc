/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pythonintern
 *
 * Read, write and hash an image's pixels as they are stored (8 bits or float), without the copy
 * of the whole image as 32-bit floats that `Image.pixels` makes for every access.
 */

#include <Python.h>

#include <algorithm>
#include <cstring>

#include "xxhash.h"

#include "BLI_math_base_c.hh"
#include "BLI_rect.hh"
#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "DNA_image_types.h"

#include "BKE_image.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"
#include "IMB_partial_update.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "../generic/py_capi_utils.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/** A `bpy.types.Image` as #Image, or nullptr with `TypeError` set. */
static Image *image_from_py(PyObject *value, const char *arg_name)
{
  if (value == nullptr || !STREQ(Py_TYPE(value)->tp_name, "Image")) {
    PyErr_Format(PyExc_TypeError,
                 "%s: expected a bpy.types.Image, not %.200s",
                 arg_name,
                 value ? Py_TYPE(value)->tp_name : "nothing");
    return nullptr;
  }
  return static_cast<Image *>(PyC_RNA_AsPointer(value, "Image"));
}

/** An image's pixels, loaded from its file when they are not yet; released on destruction. */
class Pixels {
  Image *image_;
  void *lock_ = nullptr;

 public:
  ImBuf *ibuf = nullptr;

  explicit Pixels(Image *image) : image_(image)
  {
    ibuf = BKE_image_acquire_ibuf(image_, nullptr, &lock_);
  }
  Pixels(const Pixels &) = delete;
  Pixels &operator=(const Pixels &) = delete;
  ~Pixels()
  {
    BKE_image_release_ibuf(image_, ibuf, lock_);
  }

  /** False with `ValueError` set when there are no pixels or the rectangle is not within them. */
  bool check(const int x, const int y, const int width, const int height) const
  {
    if (ibuf == nullptr || (ibuf->float_data() == nullptr && ibuf->byte_data() == nullptr)) {
      value_error("image: %s has no pixels (is its file missing?)", image_->id.name + 2);
      return false;
    }
    if (x < 0 || y < 0 || width < 1 || height < 1 || int64_t(x) + width > ibuf->x ||
        int64_t(y) + height > ibuf->y)
    {
      value_error("the rectangle %d x %d at %d, %d is not within the image, which is %d x %d",
                  width,
                  height,
                  x,
                  y,
                  ibuf->x,
                  ibuf->y);
      return false;
    }
    return true;
  }

  /** Values per pixel: bytes are always stored as four. */
  int channels() const
  {
    return ibuf->float_data() ? ibuf->channels : 4;
  }
};

PyDoc_STRVAR(
    /* Wrap. */
    py_image_read_doc,
    ".. function:: image_read(image, x, y, width, height)\n"
    "\n"
    "   A rectangle of an image's pixels, as they are stored.\n"
    "\n"
    "   :arg image: The image (:class:`bpy.types.Image`).\n"
    "   :arg x: The rectangle's left column.\n"
    "   :arg y: Its bottom row (the image's bottom row is 0).\n"
    "   :arg width: Its columns.\n"
    "   :arg height: Its rows.\n"
    "   :return: The values, the bottom row first, how many there are per pixel, and whether they\n"
    "      are float32 (else uint8, always four per pixel).\n"
    "   :rtype: tuple[bytes, int, bool]\n");
static PyObject *py_image_read(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_image = nullptr;
  int x = 0, y = 0, width = 0, height = 0;
  static const char *kwlist[] = {"image", "x", "y", "width", "height", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oiiii:image_read",
                                   const_cast<char **>(kwlist),
                                   &py_image,
                                   &x,
                                   &y,
                                   &width,
                                   &height))
  {
    return nullptr;
  }
  Image *image = image_from_py(py_image, "image");
  if (image == nullptr) {
    return nullptr;
  }
  const Pixels pixels(image);
  if (!pixels.check(x, y, width, height)) {
    return nullptr;
  }
  const bool is_float = pixels.ibuf->float_data() != nullptr;
  const int channels = pixels.channels();
  const size_t pixel_size = size_t(channels) * (is_float ? sizeof(float) : sizeof(uchar));
  const char *from = is_float ? reinterpret_cast<const char *>(pixels.ibuf->float_data()) :
                                reinterpret_cast<const char *>(pixels.ibuf->byte_data());
  const size_t row_size = pixel_size * size_t(width);
  PyObject *result = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(row_size * size_t(height)));
  if (result == nullptr) {
    return nullptr;
  }
  char *to = PyBytes_AS_STRING(result);
  for (int row = 0; row < height; row++) {
    const size_t start = size_t(y + row) * size_t(pixels.ibuf->x) + size_t(x);
    memcpy(to + size_t(row) * row_size, from + start * pixel_size, row_size);
  }
  return Py_BuildValue("(NiO)", result, channels, is_float ? Py_True : Py_False);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_image_write_doc,
    ".. function:: image_write(image, x, y, width, height, pixels)\n"
    "\n"
    "   Replace a rectangle of an image's pixels; only that part is drawn again.\n"
    "\n"
    "   :arg image: The image (:class:`bpy.types.Image`).\n"
    "   :arg x: The rectangle's left column.\n"
    "   :arg y: Its bottom row (the image's bottom row is 0).\n"
    "   :arg width: Its columns.\n"
    "   :arg height: Its rows.\n"
    "   :arg pixels: The values, the bottom row first, as :func:`image_read` returns them: a\n"
    "      float32 buffer for a float image, else a uint8 one.\n");
static PyObject *py_image_write(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_image = nullptr, *py_pixels = nullptr;
  int x = 0, y = 0, width = 0, height = 0;
  static const char *kwlist[] = {"image", "x", "y", "width", "height", "pixels", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OiiiiO:image_write",
                                   const_cast<char **>(kwlist),
                                   &py_image,
                                   &x,
                                   &y,
                                   &width,
                                   &height,
                                   &py_pixels))
  {
    return nullptr;
  }
  Image *image = image_from_py(py_image, "image");
  if (image == nullptr) {
    return nullptr;
  }
  const Pixels pixels(image);
  if (!pixels.check(x, y, width, height)) {
    return nullptr;
  }
  const bool is_float = pixels.ibuf->float_data() != nullptr;
  const int channels = pixels.channels();
  const int64_t num = int64_t(width) * height * channels;
  PyBuf buffer;
  if (!buffer.acquire(py_pixels, is_float ? 'f' : 'B', num, "pixels")) {
    return nullptr;
  }
  if (buffer.size() != num) {
    return value_error("pixels: expected %lld values (width * height * %d), got %lld",
                       (long long)num,
                       channels,
                       (long long)buffer.size());
  }
  const size_t pixel_size = size_t(channels) * (is_float ? sizeof(float) : sizeof(uchar));
  const size_t row_size = pixel_size * size_t(width);
  const char *from = is_float ? reinterpret_cast<const char *>(buffer.span<float>().data()) :
                                reinterpret_cast<const char *>(buffer.span<uchar>().data());
  char *to = is_float ? reinterpret_cast<char *>(pixels.ibuf->float_data_for_write()) :
                        reinterpret_cast<char *>(pixels.ibuf->byte_data_for_write());
  for (int row = 0; row < height; row++) {
    const size_t start = size_t(y + row) * size_t(pixels.ibuf->x) + size_t(x);
    memcpy(to + start * pixel_size, from + size_t(row) * row_size, row_size);
  }
  rcti region;
  BLI_rcti_init(&region, x, x + width, y, y + height);
  IMB_partial_update_mark_region(pixels.ibuf, region);
  IMB_mark_dirty(pixels.ibuf);
  WM_main_add_notifier(NC_IMAGE | ND_DISPLAY, &image->id);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_image_hash_doc,
    ".. function:: image_hash(image)\n"
    "\n"
    "   A hash of an image's size and pixels, read where they are stored: two images with the\n"
    "   same hash hold the same picture.\n"
    "\n"
    "   :arg image: The image (:class:`bpy.types.Image`).\n"
    "   :return: 16 bytes.\n"
    "   :rtype: bytes\n");
static PyObject *py_image_hash(PyObject * /*self*/, PyObject *py_image)
{
  Image *image = image_from_py(py_image, "image");
  if (image == nullptr) {
    return nullptr;
  }
  const Pixels pixels(image);
  if (!pixels.check(0, 0, 1, 1)) {
    return nullptr;
  }
  const bool is_float = pixels.ibuf->float_data() != nullptr;
  const int channels = pixels.channels();
  const int64_t header[4] = {pixels.ibuf->x, pixels.ibuf->y, channels, is_float};
  const size_t size = size_t(pixels.ibuf->x) * size_t(pixels.ibuf->y) * size_t(channels) *
                      (is_float ? sizeof(float) : sizeof(uchar));
  const void *data = is_float ? static_cast<const void *>(pixels.ibuf->float_data()) :
                                static_cast<const void *>(pixels.ibuf->byte_data());
  XXH3_state_t *state = XXH3_createState();
  XXH3_128bits_reset(state);
  XXH3_128bits_update(state, header, sizeof(header));
  XXH3_128bits_update(state, data, size);
  XXH128_canonical_t digest;
  XXH128_canonicalFromHash(&digest, XXH3_128bits_digest(state));
  XXH3_freeState(state);
  return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(digest.digest),
                                   sizeof(digest.digest));
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef image_methods[] = {
    {"image_read", (PyCFunction)py_image_read, METH_VARARGS | METH_KEYWORDS, py_image_read_doc},
    {"image_write", (PyCFunction)py_image_write, METH_VARARGS | METH_KEYWORDS, py_image_write_doc},
    {"image_hash", py_image_hash, METH_O, py_image_hash_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
