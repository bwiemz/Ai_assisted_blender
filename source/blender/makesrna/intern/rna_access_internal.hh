/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 */

#pragma once

#include "rna_internal_types.hh"

namespace blender {

struct IDProperty;
struct PropertyRNAOrID;

/**
 * Check if the given property should be allowed to access/use the given PointerRNA data.
 *
 * This is usually the case, but e.g. during bpy introspection, code can use a meta-type PointerRNA
 * (like a Struct or Property one) with a property from the actual type.
 *
 * This function simply checks that the `StructFlag::STRUCT_RNA_DEFINITION` of the PointerRNA's
 * type, and the `PropertyFlagIntern::PROP_INTERN_RNA_DEFINITION` of the PropertyRNA's definition,
 * are either both set, or both unset.
 */
bool rna_property_can_access_pointer_data(const blender::PointerRNA &ptr, PropertyRNA &prop);

/**
 * This function initializes a #PropertyRNAOrID with all required info, from a given #PropertyRNA
 * and #PointerRNA data. It deals properly with the three cases
 * (static RNA, runtime RNA, and #IDProperty).
 * \warning given `ptr` #PointerRNA is assumed to be a valid data one here, calling code is
 * responsible to ensure that.
 */
void rna_property_rna_or_id_get(PropertyRNA *prop,
                                PointerRNA *ptr,
                                PropertyRNAOrID *r_prop_rna_or_id);

/**
 * Get or set \a name of every item of a collection of mesh elements or shape key points, as whole
 * arrays, which is much faster than an item at a time and gives the same result.
 *
 * \return False when it did nothing: the property has no such array, or \a array is of another
 * type or length.
 */
bool rna_foreach_arrays(
    PointerRNA *ptr, PropertyRNA *prop, const char *name, const RawArray &array, bool set);

void rna_idproperty_touch(IDProperty *idprop);
IDProperty *rna_idproperty_find(PointerRNA *ptr, const char *name);

IDProperty *rna_system_idproperty_find(PointerRNA *ptr, const char *name);

/**
 * Find the property which uses the given nested struct.
 */
PropertyRNA *rna_struct_find_nested(PointerRNA *ptr, StructRNA *srna);

}  // namespace blender
