// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

namespace BlenderLink
{
    /// <summary>Makes a level, or what is scattered over one, of what its file says.</summary>
    sealed class BlenderBuilder
    {
        readonly AssetImportContext m_Context;
        readonly string m_Folder;
        /// <summary>Each model and figure as it is to stand there, to be copied: by its file, those not solid apart.</summary>
        readonly Dictionary<string, GameObject> m_Ready = new Dictionary<string, GameObject>();
        readonly SortedSet<string> m_Missing = new SortedSet<string>();

        BlenderBuilder(AssetImportContext context, string folder)
        {
            m_Context = context;
            m_Folder = folder;
        }

        /// <summary>The files a level is made of, so that Unity takes them in before it.</summary>
        internal static string[] Needs(string path, string folder)
        {
            var level = BlenderLevel.Read(path);
            if (level == null)
                return new string[0];
            var files = new SortedSet<string>();
            foreach (var asset in level.models.Concat(level.figures).Concat(level.scattered))
            {
                files.Add(folder + "/" + asset.file);
                if (asset.collision != "")
                    files.Add(folder + "/" + asset.collision);
                files.UnionWith(asset.moves.Select(each => folder + "/" + each.file));
                files.UnionWith(asset.slots.Select(each => BlenderLevel.MaterialAt(folder, each.material)));
            }
            return files.ToArray();
        }

        internal static void Build(AssetImportContext context, string folder)
        {
            var level = BlenderLevel.Read(context.assetPath);
            if (level == null)
            {
                context.LogImportError(context.assetPath + " is not what Blender wrote");
                return;
            }
            context.DependsOnCustomDependency(BlenderWatcher.Pipeline);
            var builder = new BlenderBuilder(context, folder);
            try
            {
                var root = builder.Make(level);
                context.AddObjectToAsset("level", root);
                context.SetMainObject(root);
            }
            finally
            {
                foreach (var ready in builder.m_Ready.Values)
                    if (ready != null)
                        Object.DestroyImmediate(ready);
            }
            foreach (var missing in builder.m_Missing)
                context.LogImportWarning($"{context.assetPath}: {missing} is not in the project");
        }

        GameObject Make(BlenderLevel level)
        {
            var root = new GameObject(level.name);
            var parents = new Dictionary<string, Transform> { [""] = root.transform };
            var models = level.models.ToDictionary(each => each.name);
            var figures = level.figures.ToDictionary(each => each.name);
            var scattered = level.scattered.ToDictionary(each => each.name);
            foreach (var thing in level.things)
            {
                if (!parents.TryGetValue(thing.parent, out var parent))
                    parent = root.transform;
                GameObject made;
                switch (thing.kind)
                {
                    case "model":
                        made = Copy(Ready(models, thing.of), parent);
                        break;
                    case "figure":
                        made = Copy(Ready(figures, thing.of), parent);
                        break;
                    case "scattered":
                        made = Copy(Ready(scattered, thing.of), parent);
                        break;
                    case "many":
                        made = Many(Ready(models, thing.of, many: true), thing, parent);
                        break;
                    default:
                        made = new GameObject();
                        made.transform.SetParent(parent, false);
                        if (thing.kind == "light")
                            Shine(made.AddComponent<Light>(), thing.light);
                        break;
                }
                if (made == null)
                    continue;
                made.name = thing.name;
                Put(made.transform, thing.place, 0);
                if (thing.kind == "group")
                    parents[thing.name] = made.transform;
            }
            return root;
        }

        static GameObject Copy(GameObject ready, Transform parent)
        {
            return ready == null ? null : Object.Instantiate(ready, parent, false);
        }

        static GameObject Many(GameObject ready, BlenderLevel.Thing thing, Transform parent)
        {
            if (ready == null)
                return null;
            var all = new GameObject();
            all.transform.SetParent(parent, false);
            for (var at = 0; at + 10 <= thing.rows.Length; at += 10)
            {
                var one = Copy(ready, all.transform);
                one.name = thing.of + " " + (at / 10 + 1);
                Put(one.transform, thing.rows, at);
            }
            return all;
        }

        /// <summary>Sets something down: what it has of a position of its own comes on top.</summary>
        static void Put(Transform what, float[] numbers, int at)
        {
            var position = new Vector3(numbers[at], numbers[at + 1], numbers[at + 2]);
            var turn = new Quaternion(numbers[at + 3], numbers[at + 4], numbers[at + 5], numbers[at + 6]).normalized;
            var scale = new Vector3(numbers[at + 7], numbers[at + 8], numbers[at + 9]);
            what.localPosition = position + turn * Vector3.Scale(scale, what.localPosition);
            what.localRotation = turn * what.localRotation;
            what.localScale = Vector3.Scale(scale, what.localScale);
        }

        /// <summary>A model or figure, wearing its materials, solid or moving: null when it is not in the project.</summary>
        GameObject Ready(Dictionary<string, BlenderLevel.Asset> all, string name, bool many = false)
        {
            if (!all.TryGetValue(name, out var about))
            {
                m_Missing.Add(name);
                return null;
            }
            var key = about.file + (many ? " many" : "");
            if (m_Ready.TryGetValue(key, out var ready))
                return ready;
            var source = Load<GameObject>(about.file);
            if (source != null)
            {
                ready = Object.Instantiate(source);
                Dress(ready, about);
                if (about.moves.Length > 0)
                    SetMoving(ready, about);
                if (!many)
                    MakeSolid(ready, about);
            }
            m_Ready[key] = ready;
            return ready;
        }

        /// <summary>An asset that is copied from: when it changes, the level is made anew.</summary>
        T Load<T>(string file) where T : Object
        {
            var path = m_Folder + "/" + file;
            m_Context.DependsOnArtifact(path);
            var found = AssetDatabase.LoadAssetAtPath<T>(path);
            if (found == null)
                m_Missing.Add(file);
            return found;
        }

        void Dress(GameObject what, BlenderLevel.Asset about)
        {
            var materials = new Dictionary<string, Material>();
            foreach (var slot in about.slots)
            {
                var path = BlenderLevel.MaterialAt(m_Folder, slot.material);
                var material = BlenderLevel.Name<Material>(m_Context, path);
                if (material == null)
                    m_Missing.Add("the material " + slot.material);
                else
                    materials[slot.slot] = material;
            }
            var own = m_Folder + "/" + about.file;
            foreach (var renderer in what.GetComponentsInChildren<Renderer>(true))
            {
                var worn = renderer.sharedMaterials;
                for (var index = 0; index < worn.Length; index++)
                    // One that is not from the model's own file is one it was given in the project.
                    if (worn[index] != null && AssetDatabase.GetAssetPath(worn[index]) == own
                        && materials.TryGetValue(worn[index].name, out var material))
                        worn[index] = material;
                renderer.sharedMaterials = worn;
            }
        }

        /// <summary>Gives a figure its actions: the first plays, and the others are there to be gone to.</summary>
        void SetMoving(GameObject figure, BlenderLevel.Asset about)
        {
            var controller = new AnimatorController { name = about.name };
            controller.AddLayer("Base Layer");
            m_Context.AddObjectToAsset(about.file + " controller", controller);
            foreach (var move in about.moves)
            {
                var clip = Clip(move);
                if (clip != null)
                    controller.AddMotion(clip).name = move.name;
            }
            var machine = controller.layers[0].stateMachine;
            m_Context.AddObjectToAsset(about.file + " machine", machine);
            foreach (var state in machine.states)
                m_Context.AddObjectToAsset(about.file + " state " + state.state.name, state.state);
            if (!figure.TryGetComponent<Animator>(out var animator))
                animator = figure.AddComponent<Animator>();
            animator.runtimeAnimatorController = controller;
        }

        AnimationClip Clip(BlenderLevel.Move move)
        {
            var path = m_Folder + "/" + move.file;
            m_Context.DependsOnArtifact(path);
            var clip = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>()
                .FirstOrDefault(each => !each.name.StartsWith("__preview__"));
            if (clip == null)
            {
                m_Missing.Add(move.file);
                return null;
            }
            if (!move.loop)
                return clip;
            // In its own file whether it goes round is left to whoever uses that.
            var round = Object.Instantiate(clip);
            round.name = move.name;
            var settings = AnimationUtility.GetAnimationClipSettings(round);
            settings.loopTime = true;
            AnimationUtility.SetAnimationClipSettings(round, settings);
            m_Context.AddObjectToAsset(move.file + " loop", round);
            return round;
        }

        /// <summary>Lets a model be bumped into: the shapes Blender made for that, or else its own.</summary>
        void MakeSolid(GameObject what, BlenderLevel.Asset about)
        {
            if (about.collision != "")
            {
                var shapes = Load<GameObject>(about.collision);
                if (shapes == null)
                    return;
                foreach (var shape in shapes.GetComponentsInChildren<MeshFilter>(true))
                {
                    var solid = new GameObject(shape.name);
                    solid.transform.SetParent(what.transform, false);
                    solid.transform.localPosition = shape.transform.position;
                    solid.transform.localRotation = shape.transform.rotation;
                    solid.transform.localScale = shape.transform.lossyScale;
                    var collider = solid.AddComponent<MeshCollider>();
                    collider.convex = true;
                    collider.sharedMesh = shape.sharedMesh;
                }
            }
            else if (about.solid)
            {
                // Of a model with coarser versions of itself for far away, the finest.
                var finest = what.TryGetComponent<LODGroup>(out var group) ? group.GetLODs()[0].renderers : null;
                foreach (var filter in what.GetComponentsInChildren<MeshFilter>(true))
                    if (finest == null || finest.Contains(filter.GetComponent<Renderer>()))
                        filter.gameObject.AddComponent<MeshCollider>().sharedMesh = filter.sharedMesh;
            }
        }

        static void Shine(Light light, BlenderLevel.Lamp lamp)
        {
            var pipeline = GraphicsSettings.currentRenderPipeline;
            var strength = lamp.energy;
            var range = lamp.range;
            switch (lamp.type)
            {
                case "SUN":
                    light.type = LightType.Directional;
                    break;
                case "SPOT":
                    light.type = LightType.Spot;
                    light.spotAngle = Mathf.Clamp(lamp.angle, 1f, 179f);
                    var edge = Mathf.Cos(0.5f * light.spotAngle * Mathf.Deg2Rad);
                    light.innerSpotAngle = 2f * Mathf.Rad2Deg * Mathf.Acos(Mathf.Lerp(edge, 1f, lamp.blend));
                    break;
                case "AREA":  // most of Unity's pipelines have none that shines while one plays: a wide spot
                    light.type = LightType.Spot;
                    light.spotAngle = 179f;
                    light.innerSpotAngle = 0f;
                    break;
                default:
                    light.type = LightType.Point;
                    break;
            }
            if (pipeline == null)
            {
                if (lamp.type != "SUN")
                {
                    // There a lamp gives intensity / (1 + 25 (distance / range)^2), and not one over the distance squared.
                    range = Mathf.Max(Mathf.Min(range, 5f * Mathf.Sqrt(strength)), 0.5f);
                    strength *= 25f / (range * range);
                }
                if (QualitySettings.activeColorSpace == ColorSpace.Linear && !GraphicsSettings.lightsUseLinearIntensity)
                    strength = Mathf.LinearToGammaSpace(strength);
            }
            else if (pipeline.GetType().Name == "HDRenderPipelineAsset")
            {
                strength *= Mathf.PI;  // in lux and candela
            }
            light.intensity = strength;
            light.range = range;
            light.color = new Color(lamp.color[0], lamp.color[1], lamp.color[2]).gamma;
            light.shadows = lamp.shadow ? LightShadows.Soft : LightShadows.None;
        }
    }
}
