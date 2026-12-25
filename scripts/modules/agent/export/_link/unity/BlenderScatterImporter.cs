// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System.IO;
using UnityEditor.AssetImporters;

namespace BlenderLink
{
    /// <summary>Reads what one object in Blender puts into a level in great numbers. It has a file of its own, so that it is
    /// not made anew each time something else in the level moves.</summary>
    [ScriptedImporter(1, "blenderscatter", 1900)]
    class BlenderScatterImporter : ScriptedImporter
    {
        public override void OnImportAsset(AssetImportContext ctx)
        {
            BlenderBuilder.Build(ctx, Folder(ctx.assetPath));
        }

        static string[] GatherDependenciesFromSourceFile(string path)
        {
            return BlenderBuilder.Needs(path, Folder(path));
        }

        /// <summary>The level's folder: these files are in one in it.</summary>
        static string Folder(string path)
        {
            return Path.GetDirectoryName(Path.GetDirectoryName(path)).Replace('\\', '/');
        }
    }
}
