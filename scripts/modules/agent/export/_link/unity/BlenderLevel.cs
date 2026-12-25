// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;

#pragma warning disable 0649  // what is read from JSON is never set here

namespace BlenderLink
{
    /// <summary>What Blender writes into a .blenderlevel (what stands where), and into a .blenderscatter (what one object
    /// puts there in great numbers).</summary>
    [Serializable]
    class BlenderLevel
    {
        [Serializable]
        internal class Slot
        {
            /// <summary>What the material is called in the model's file, and what in the project.</summary>
            public string slot = "", material = "";
        }

        /// <summary>One action of a figure.</summary>
        [Serializable]
        internal class Move
        {
            public string name = "", file = "";
            public bool loop;
        }

        /// <summary>A model or a figure. Its files are named from the level's folder on.</summary>
        [Serializable]
        internal class Asset
        {
            public string name = "", file = "", collision = "";
            public bool solid;
            public Slot[] slots = Array.Empty<Slot>();
            public Move[] moves = Array.Empty<Move>();
        }

        [Serializable]
        internal class Lamp
        {
            public string type = "";
            /// <summary>A linear colour, and what a white surface facing the light shows from a metre away.</summary>
            public float[] color = Array.Empty<float>();
            public float energy, range, angle, blend;
            public bool shadow;
        }

        [Serializable]
        internal class Thing
        {
            public string name = "", parent = "", kind = "", of = "";
            /// <summary>Ten numbers: the position, the rotation (x, y, z, w) and the scale. In rows, one place after
            /// another.</summary>
            public float[] place = Array.Empty<float>(), rows = Array.Empty<float>();
            public Lamp light = new Lamp();
        }

        public string format = "", name = "";
        public int version;
        public Asset[] models = Array.Empty<Asset>(), figures = Array.Empty<Asset>(), scattered = Array.Empty<Asset>();
        public Thing[] things = Array.Empty<Thing>();

        /// <summary>The level in a file; null when that is not one.</summary>
        internal static BlenderLevel Read(string path)
        {
            try
            {
                var level = JsonUtility.FromJson<BlenderLevel>(File.ReadAllText(path));
                return level != null && level.format == "AGENT_LEVEL" ? level : null;
            }
            catch (ArgumentException)
            {
                return null;
            }
        }

        internal static string MaterialAt(string folder, string material)
        {
            return folder + "/materials/" + material + ".blendermaterial";
        }

        /// <summary>
        /// An asset only named by what is imported, not copied into it: when it changes, nothing need be imported anew,
        /// but when it comes to be.
        /// </summary>
        internal static T Name<T>(AssetImportContext context, string path) where T : UnityEngine.Object
        {
#if UNITY_6000_0_OR_NEWER
            return context.GetReferenceToAssetMainObject(path) as T;
#else
            var found = AssetDatabase.LoadAssetAtPath<T>(path);
            if (found == null)
                context.DependsOnArtifact(path);
            return found;
#endif
        }
    }
}
