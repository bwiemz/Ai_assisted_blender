// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System.IO;
using UnityEditor.AssetImporters;

namespace BlenderLink
{
    /// <summary>Reads a level Blender sent as one thing to drag into scenes.</summary>
    [ScriptedImporter(1, "blenderlevel", 2000)]
    class BlenderLevelImporter : ScriptedImporter
    {
        public override void OnImportAsset(AssetImportContext ctx)
        {
            BlenderBuilder.Build(ctx, Path.GetDirectoryName(ctx.assetPath).Replace('\\', '/'));
        }

        static string[] GatherDependenciesFromSourceFile(string path)
        {
            return BlenderBuilder.Needs(path, Path.GetDirectoryName(path).Replace('\\', '/'));
        }
    }
}
