// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using UnityEditor;
using UnityEngine;

#pragma warning disable 0649  // what is read from JSON is never set here

namespace BlenderLink
{
    /// <summary>
    /// Has Unity take in the models and pictures Blender sent the way they are meant. That is set once, when a file is
    /// new: what somebody then changes in the Inspector stays.
    /// </summary>
    class BlenderFiles : AssetPostprocessor
    {
        const string About = ".link/files.json";

        /// <summary>What Blender says of the files in a level's folder.</summary>
        [Serializable]
        internal class Files
        {
            public string[] files = Array.Empty<string>();
            public Picture[] pictures = Array.Empty<Picture>();
            public BlenderLevel.Asset[] models = Array.Empty<BlenderLevel.Asset>();
        }

        [Serializable]
        internal class Picture
        {
            public string file = "";
            public bool srgb, normal, cut;
        }

        internal static Files Read(string folder)
        {
            var path = Path.Combine(folder, About);
            return File.Exists(path) ? JsonUtility.FromJson<Files>(File.ReadAllText(path)) ?? new Files() : new Files();
        }

        // Only this one: with a method for models or pictures here, Unity would import all of the project's anew.
        void OnPreprocessAsset()
        {
            if (!assetPath.StartsWith(BlenderWatcher.Home + "/", StringComparison.Ordinal))
                return;
            var parts = assetPath.Split('/');
            if (parts.Length < 5)
                return;
            var folder = string.Join("/", parts, 0, 3);
            var file = string.Join("/", parts, 3, parts.Length - 3);
            if (assetImporter is TextureImporter picture && assetImporter.importSettingsMissing)
            {
                var about = Array.Find(Read(folder).pictures, each => each.file == file);
                if (about == null)
                    return;
                picture.textureType = about.normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
                picture.sRGBTexture = about.srgb && !about.normal;
                if (about.cut)  // or leaves far off, where a pixel is many leaves and gaps, would be all gaps
                {
                    picture.mipMapsPreserveCoverage = true;
                    picture.alphaTestReferenceValue = 0.5f;
                }
            }
            else if (assetImporter is ModelImporter model)
            {
                if (assetImporter.importSettingsMissing)
                    Set(model, parts[3] == "figures", parts[4]);
                var about = Array.Find(Read(folder).models, each => each.file == file);
                if (about != null)
                    Dress(model, folder, about);
            }
        }

        static void Set(ModelImporter model, bool figure, string file)
        {
            model.importCameras = false;
            model.importLights = false;
            // An action of a figure has a file of its own: figure@action.fbx.
            model.importAnimation = figure && file.Contains("@");
            model.animationType = figure ? ModelImporterAnimationType.Generic : ModelImporterAnimationType.None;
            model.preserveHierarchy = figure;  // or a figure's bones and those its movements name would not match
        }

        /// <summary>Has a model wear Blender's materials also where it is used by itself. (A level sees to its own.)</summary>
        static void Dress(ModelImporter model, string folder, BlenderLevel.Asset about)
        {
            var worn = model.GetExternalObjectMap();
            foreach (var slot in about.slots)
            {
                var place = new AssetImporter.SourceAssetIdentifier(typeof(Material), slot.slot);
                var material = AssetDatabase.LoadAssetAtPath<Material>(BlenderLevel.MaterialAt(folder, slot.material));
                if (material != null && !worn.ContainsKey(place))
                    model.AddRemap(place, material);
            }
        }
    }
}
