// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

// As much of Unity as the link in scripts/modules/agent/export/_link/unity asks of it, so that the link can be run where
// there is no Unity: how things sit in one another, what a prefab copies, and how files are found and taken in. It is
// written from Unity's documentation; it draws nothing, and proves nothing about Unity itself.

#pragma warning disable 0067, 0649

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;

namespace UnityEngine
{
    public struct Vector2
    {
        public float x, y;
        public Vector2(float x, float y) { this.x = x; this.y = y; }
    }

    public struct Vector3
    {
        public float x, y, z;
        public Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }
        public static Vector3 one => new Vector3(1, 1, 1);
        public static Vector3 Scale(Vector3 a, Vector3 b) => new Vector3(a.x * b.x, a.y * b.y, a.z * b.z);
        public static Vector3 operator +(Vector3 a, Vector3 b) => new Vector3(a.x + b.x, a.y + b.y, a.z + b.z);
    }

    public struct Quaternion
    {
        public float x, y, z, w;
        public Quaternion(float x, float y, float z, float w) { this.x = x; this.y = y; this.z = z; this.w = w; }
        public static Quaternion identity => new Quaternion(0, 0, 0, 1);
        public Quaternion normalized
        {
            get
            {
                var size = MathF.Sqrt(x * x + y * y + z * z + w * w);
                return new Quaternion(x / size, y / size, z / size, w / size);
            }
        }
        public static Quaternion operator *(Quaternion a, Quaternion b) => new Quaternion(
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
            a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
        public static Vector3 operator *(Quaternion q, Vector3 v)
        {
            var turned = q * new Quaternion(v.x, v.y, v.z, 0) * new Quaternion(-q.x, -q.y, -q.z, q.w);
            return new Vector3(turned.x, turned.y, turned.z);
        }
    }

    public struct Color
    {
        public float r, g, b, a;
        public Color(float r, float g, float b, float a = 1f) { this.r = r; this.g = g; this.b = b; this.a = a; }
        public Color gamma => new Color(Mathf.LinearToGammaSpace(r), Mathf.LinearToGammaSpace(g), Mathf.LinearToGammaSpace(b), a);
        public float maxColorComponent => Math.Max(r, Math.Max(g, b));
    }

    public struct Hash128
    {
        public string of;
        public static Hash128 Compute(string of) => new Hash128 { of = of };
    }

    public static class Mathf
    {
        public const float PI = MathF.PI, Deg2Rad = PI / 180f, Rad2Deg = 180f / PI;
        public static float Sqrt(float a) => MathF.Sqrt(a);
        public static float Cos(float a) => MathF.Cos(a);
        public static float Acos(float a) => MathF.Acos(a);
        public static float Min(float a, float b) => Math.Min(a, b);
        public static float Max(float a, float b) => Math.Max(a, b);
        public static float Clamp(float a, float low, float high) => Math.Min(Math.Max(a, low), high);
        public static float Lerp(float a, float b, float t) => a + (b - a) * Clamp(t, 0f, 1f);
        public static float LinearToGammaSpace(float a) =>
            a <= 0f ? 0f : a <= 0.0031308f ? 12.92f * a : a < 1f ? 1.055f * MathF.Pow(a, 0.4166667f) - 0.055f : MathF.Pow(a, 0.45454545f);
    }

    public class Object
    {
        public virtual string name { get; set; } = "";
        /// <summary>The file it is from.</summary>
        internal string path = "";
        internal bool gone;
        internal static readonly List<GameObject> scene = new List<GameObject>();

        public static implicit operator bool(Object a) => !(a == null);
        public static bool operator ==(Object a, Object b)
        {
            if (a is null || a.gone)
                return b is null || b.gone;
            return ReferenceEquals(a, b);
        }
        public static bool operator !=(Object a, Object b) => !(a == b);
        public override bool Equals(object other) => ReferenceEquals(this, other);
        public override int GetHashCode() => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(this);

        internal virtual Object Copied()
        {
            var copy = (Object)MemberwiseClone();
            copy.path = "";
            return copy;
        }
        public static T Instantiate<T>(T of) where T : Object
        {
            var copy = (T)of.Copied();
            copy.name = of.name + "(Clone)";
            if (copy is GameObject made)
                scene.Add(made);
            return copy;
        }
        public static T Instantiate<T>(T of, Transform parent, bool worldPositionStays) where T : Object
        {
            var copy = Instantiate(of);
            if (copy is GameObject made)
                made.transform.SetParent(parent, worldPositionStays);
            return copy;
        }
        public static void DestroyImmediate(Object of)
        {
            of.gone = true;
            if (of is GameObject made)
                scene.Remove(made);
        }
    }

    public class Component : Object
    {
        public GameObject gameObject { get; internal set; }
        public Transform transform => gameObject.transform;
        public override string name { get => gameObject.name; set => gameObject.name = value; }
        public T GetComponent<T>() => gameObject.GetComponent<T>();
        internal override Object Copied() => (Object)MemberwiseClone();
    }

    public class Transform : Component
    {
        internal readonly List<Transform> children = new List<Transform>();
        public Transform parent { get; private set; }
        public Vector3 localPosition;
        public Quaternion localRotation = Quaternion.identity;
        public Vector3 localScale = Vector3.one;

        public void SetParent(Transform to, bool worldPositionStays)
        {
            if (worldPositionStays)
                throw new NotSupportedException();
            parent?.children.Remove(this);
            parent = to;
            to.children.Add(this);
            Object.scene.Remove(gameObject);
        }
        public Quaternion rotation => parent is null ? localRotation : parent.rotation * localRotation;
        public Vector3 position => parent is null ? localPosition
            : parent.position + parent.rotation * Vector3.Scale(parent.lossyScale, localPosition);
        /// <summary>Right where nothing is turned below what is scaled unevenly.</summary>
        public Vector3 lossyScale => parent is null ? localScale : Vector3.Scale(parent.lossyScale, localScale);
    }

    public class GameObject : Object
    {
        internal List<Component> components = new List<Component>();
        public Transform transform { get; private set; }

        public GameObject(string name = "New Game Object")
        {
            this.name = name;
            transform = AddComponent<Transform>();
            scene.Add(this);
        }
        public T AddComponent<T>() where T : Component, new()
        {
            var made = new T { gameObject = this };
            components.Add(made);
            return made;
        }
        public T GetComponent<T>() => components.OfType<T>().FirstOrDefault();
        public bool TryGetComponent<T>(out T found) => (found = GetComponent<T>()) != null;
        public T[] GetComponentsInChildren<T>(bool includeInactive) => All().SelectMany(each => each.components.OfType<T>()).ToArray();
        internal IEnumerable<GameObject> All() => transform.children.SelectMany(each => each.gameObject.All()).Prepend(this);

        internal override Object Copied()
        {
            var were = new Dictionary<object, object>();
            var copy = Copied(were);
            foreach (var group in copy.GetComponentsInChildren<LODGroup>(true))
                group.lods = group.lods.Select(each => new LOD(each.screenRelativeTransitionHeight,
                    each.renderers.Select(one => (Renderer)were[one]).ToArray())).ToArray();
            return copy;
        }
        GameObject Copied(Dictionary<object, object> were)
        {
            var copy = new GameObject(name);
            scene.Remove(copy);
            copy.components.Clear();
            foreach (var each in components)
            {
                Component made;
                if (each is Transform place)
                    made = copy.transform = new Transform { localPosition = place.localPosition, localRotation = place.localRotation, localScale = place.localScale };
                else
                    made = (Component)each.Copied();
                made.gameObject = copy;
                copy.components.Add(made);
                were[each] = made;
            }
            foreach (var child in transform.children)
                child.gameObject.Copied(were).transform.SetParent(copy.transform, false);
            return copy;
        }
    }

    public class Mesh : Object { internal float[] points = Array.Empty<float>(); }
    public class MeshFilter : Component { public Mesh sharedMesh; }
    public class MeshCollider : Component { public Mesh sharedMesh; public bool convex; }
    public class Renderer : Component
    {
        Material[] m_Worn = Array.Empty<Material>();
        public Material[] sharedMaterials { get => (Material[])m_Worn.Clone(); set => m_Worn = (Material[])value.Clone(); }
    }
    public class MeshRenderer : Renderer { }
    public class SkinnedMeshRenderer : Renderer { public Mesh sharedMesh; }
    public struct LOD
    {
        public float screenRelativeTransitionHeight;
        public Renderer[] renderers;
        public LOD(float height, Renderer[] renderers) { screenRelativeTransitionHeight = height; this.renderers = renderers; }
    }
    public class LODGroup : Component { internal LOD[] lods = Array.Empty<LOD>(); public LOD[] GetLODs() => lods; }

    public enum LightType { Spot, Directional, Point }
    public enum LightShadows { None, Hard, Soft }
    public class Light : Component
    {
        public LightType type = LightType.Point;
        public float intensity = 1f, range = 10f, spotAngle = 30f, innerSpotAngle = 21.8f;
        public Color color;
        public LightShadows shadows;
    }

    public class Texture : Object { }
    public class Texture2D : Texture { internal bool normal, srgb; }
    public class Shader : Object
    {
        internal HashSet<string> properties = new HashSet<string>();
        internal static readonly Dictionary<string, Shader> all = new Dictionary<string, Shader>();
        public static Shader Find(string name) => all.TryGetValue(name, out var found) ? found : null;
    }
    public enum MaterialGlobalIlluminationFlags { None, RealtimeEmissive, BakedEmissive, AnyEmissive, EmissiveIsBlack }
    public class Material : Object
    {
        internal readonly SortedDictionary<string, object> values = new SortedDictionary<string, object>(StringComparer.Ordinal);
        internal readonly SortedSet<string> keywords = new SortedSet<string>(StringComparer.Ordinal);
        internal readonly Shader shader;
        public bool enableInstancing, doubleSidedGI;
        public int renderQueue;
        public MaterialGlobalIlluminationFlags globalIlluminationFlags;
        public Material(Shader shader) { this.shader = shader; }
        public bool HasProperty(string name) => shader.properties.Contains(name);
        void Set(string name, object value)
        {
            if (!HasProperty(name.Split(' ')[0]))
                throw new ArgumentException($"{shader.name} has no {name}");
            values[name] = value;
        }
        public void SetFloat(string name, float value) => Set(name, value);
        public void SetColor(string name, Color value) => Set(name, new[] { value.r, value.g, value.b, value.a });
        public void SetTexture(string name, Texture value) => Set(name, value == null ? "" : value.path);
        public void SetTextureScale(string name, Vector2 value) => Set(name + " scale", new[] { value.x, value.y });
        public void SetOverrideTag(string tag, string value) { }
        public void SetShaderPassEnabled(string pass, bool on) { }
        public void EnableKeyword(string keyword) => keywords.Add(keyword);
        public void DisableKeyword(string keyword) => keywords.Remove(keyword);
    }

    public class RuntimeAnimatorController : Object { }
    public class Motion : Object { }
    public sealed class AnimationClip : Motion { internal bool loop; }
    public class Animator : Component { public RuntimeAnimatorController runtimeAnimatorController; }

    public enum ColorSpace { Gamma, Linear }
    public static class QualitySettings { public static ColorSpace activeColorSpace = ColorSpace.Linear; }
    public enum LogType { Error, Assert, Warning, Log, Exception }
    public static class Application
    {
        public delegate void LogCallback(string condition, string stackTrace, LogType type);
        public static event LogCallback logMessageReceived;
        public static string unityVersion => "0.0.0 (stand-in)";
        internal static void Say(string message, LogType type) => logMessageReceived?.Invoke(message, "", type);
    }
    public static class Debug
    {
        internal static readonly List<string> said = new List<string>();
        static void Say(object message, LogType type) { said.Add($"{type}: {message}"); Application.Say(message.ToString(), type); }
        public static void Log(object message) => Say(message, LogType.Log);
        public static void LogWarning(object message) => Say(message, LogType.Warning);
        public static void LogError(object message) => Say(message, LogType.Error);
    }
    public static class JsonUtility
    {
        static readonly JsonSerializerOptions s_Options = new JsonSerializerOptions { IncludeFields = true, WriteIndented = true };
        public static T FromJson<T>(string json)
        {
            try
            {
                return JsonSerializer.Deserialize<T>(json, s_Options);
            }
            catch (JsonException ex)
            {
                throw new ArgumentException(ex.Message);
            }
        }
        public static string ToJson(object of, bool prettyPrint) => JsonSerializer.Serialize(of, of.GetType(), s_Options);
    }
}

namespace UnityEngine.Rendering
{
    public enum BlendMode { Zero = 0, One = 1, OneMinusSrcAlpha = 10 }
    public enum CullMode { Off, Front, Back }
    public enum RenderQueue { Geometry = 2000, AlphaTest = 2450, Transparent = 3000 }
    public class RenderPipelineAsset : Object { public virtual Shader defaultShader => null; }
    public static class GraphicsSettings
    {
        public static RenderPipelineAsset currentRenderPipeline;
        public static bool lightsUseLinearIntensity;
    }
}

namespace UnityEditor.Animations
{
    using UnityEngine;

    public class AnimatorState : Object { public Motion motion; }
    public struct ChildAnimatorState { public AnimatorState state; }
    public class AnimatorStateMachine : Object
    {
        internal readonly List<AnimatorState> held = new List<AnimatorState>();
        public ChildAnimatorState[] states => held.Select(each => new ChildAnimatorState { state = each }).ToArray();
    }
    public class AnimatorControllerLayer { public string name = ""; public AnimatorStateMachine stateMachine; }
    public sealed class AnimatorController : RuntimeAnimatorController
    {
        readonly List<AnimatorControllerLayer> m_Layers = new List<AnimatorControllerLayer>();
        public AnimatorControllerLayer[] layers => m_Layers.ToArray();
        public void AddLayer(string name) =>
            m_Layers.Add(new AnimatorControllerLayer { name = name, stateMachine = new AnimatorStateMachine { name = name } });
        public AnimatorState AddMotion(Motion motion)
        {
            var state = new AnimatorState { name = motion.name, motion = motion };
            m_Layers[0].stateMachine.held.Add(state);
            return state;
        }
    }
}

namespace UnityEditor
{
    using UnityEngine;
    using AssetImporters;

    [AttributeUsage(AttributeTargets.Class)]
    public class InitializeOnLoadAttribute : Attribute { }
    public class DefaultAsset : Object { }
    public class AnimationClipSettings { public bool loopTime; }
    public static class AnimationUtility
    {
        public static AnimationClipSettings GetAnimationClipSettings(AnimationClip clip) => new AnimationClipSettings { loopTime = clip.loop };
        public static void SetAnimationClipSettings(AnimationClip clip, AnimationClipSettings settings) => clip.loop = settings.loopTime;
    }
    public static class SessionState
    {
        static readonly Dictionary<string, string> s_Held = new Dictionary<string, string>();
        public static string GetString(string key, string other) => s_Held.TryGetValue(key, out var held) ? held : other;
        public static void SetString(string key, string value) => s_Held[key] = value;
    }
    public static class EditorApplication
    {
        public delegate void CallbackFunction();
        public static CallbackFunction update;
        public static double timeSinceStartup;
        public static bool isPlayingOrWillChangePlaymode, isCompiling, isUpdating;
    }

    public class AssetImporter : Object
    {
        public struct SourceAssetIdentifier
        {
            public Type type;
            public string name;
            public SourceAssetIdentifier(Type type, string name) { this.type = type; this.name = name; }
        }
        internal readonly Dictionary<SourceAssetIdentifier, Object> external = new Dictionary<SourceAssetIdentifier, Object>();
        public bool importSettingsMissing { get; internal set; } = true;
        public void AddRemap(SourceAssetIdentifier of, Object with) => external[of] = with;
        public Dictionary<SourceAssetIdentifier, Object> GetExternalObjectMap() => external.ToDictionary(each => each.Key, each => each.Value);
    }
    public enum TextureImporterType { Default, NormalMap }
    public class TextureImporter : AssetImporter
    {
        public TextureImporterType textureType;
        public bool sRGBTexture = true, mipMapsPreserveCoverage;
        public float alphaTestReferenceValue = 0.5f;
    }
    public enum ModelImporterAnimationType { None, Legacy, Generic, Human }
    public class ModelImporter : AssetImporter
    {
        public bool importCameras = true, importLights = true, importAnimation = true, preserveHierarchy;
        public ModelImporterAnimationType animationType = ModelImporterAnimationType.Generic;
    }
    public class AssetPostprocessor
    {
        public string assetPath { get; internal set; }
        public AssetImporter assetImporter { get; internal set; }
    }

    /// <summary>The project's files as they were last taken in.</summary>
    public static class AssetDatabase
    {
        internal class Artifact
        {
            public string print = "";
            public AssetImporter importer;
            public List<Object> objects = new List<Object>();
            public Object main;
            /// <summary>What it was made of: files, with whether they were there, and what the project was like.</summary>
            public Dictionary<string, int> made = new Dictionary<string, int>();
            public Dictionary<string, string> custom = new Dictionary<string, string>();
            public int number;
        }
        internal static readonly Dictionary<string, Artifact> held = new Dictionary<string, Artifact>();
        internal static readonly List<string> taken = new List<string>();
        internal static readonly Dictionary<string, string> custom = new Dictionary<string, string>();
        static int s_Number;
        static bool s_Taking;

        public static bool IsAssetImportWorkerProcess() => false;
        public static string GetAssetPath(Object of) => of.path;
        public static Type GetMainAssetTypeAtPath(string path) => held.TryGetValue(path, out var found) ? found.main?.GetType() ?? typeof(DefaultAsset) : null;
        public static Object[] LoadAllAssetsAtPath(string path) => held.TryGetValue(path, out var found) ? found.objects.ToArray() : new Object[0];
        public static T LoadAssetAtPath<T>(string path) where T : Object => LoadAllAssetsAtPath(path).OfType<T>().FirstOrDefault();
        public static void RegisterCustomDependency(string name, Hash128 hash)
        {
            if (s_Taking)
                throw new InvalidOperationException("not while files are taken in");
            custom[name] = hash.of;
        }

        static readonly (string suffix, int queue, Type importer)[] s_Importers =
            Assembly.GetExecutingAssembly().GetTypes()
            .Where(each => each.GetCustomAttribute<ScriptedImporterAttribute>() != null)
            .Select(each => (each.GetCustomAttribute<ScriptedImporterAttribute>().ext, each.GetCustomAttribute<ScriptedImporterAttribute>().offset, each))
            .Append((".png", -1000, typeof(TextureImporter))).Append((".fbx", 0, typeof(ModelImporter)))
            .Select(each => (each.Item1.StartsWith(".") ? each.Item1 : "." + each.Item1, each.Item2, each.Item3)).ToArray();

        internal static int NumberOf(string path) => held.TryGetValue(path, out var found) ? found.number : 0;

        public static void Refresh()
        {
            var files = Directory.GetFiles("Assets", "*", SearchOption.AllDirectories).Select(each => each.Replace('\\', '/'))
                .Where(each => !each.Split('/').Any(part => part.StartsWith("."))).ToHashSet();
            foreach (var gone in held.Keys.Where(each => !files.Contains(each)).ToList())
                held.Remove(gone);
            s_Taking = true;
            try
            {
                for (var round = 0; ; round++)
                {
                    if (round == 20)
                        throw new InvalidOperationException("Unity would never be done taking these files in");
                    var todo = files.Select(path => (path, how: s_Importers.FirstOrDefault(each => path.EndsWith(each.suffix))))
                        .Where(each => each.how.importer != null && Stale(each.path)).OrderBy(each => each.how.queue).ThenBy(each => each.path, StringComparer.Ordinal)
                        .Select(each => each.path).ToList();
                    if (todo.Count == 0)
                        return;
                    foreach (var path in todo)
                        TakeIn(path, todo.ToHashSet());
                }
            }
            finally
            {
                s_Taking = false;
            }
        }

        static string Print(string path) => Convert.ToHexString(System.Security.Cryptography.SHA1.HashData(File.ReadAllBytes(path)));

        static bool Stale(string path) => !held.TryGetValue(path, out var was) || was.print != Print(path)
            || was.made.Any(each => NumberOf(each.Key) != each.Value)
            || was.custom.Any(each => custom.GetValueOrDefault(each.Key, "") != each.Value);

        static void TakeIn(string path, HashSet<string> waiting)
        {
            if (!Stale(path))
                return;
            var type = s_Importers.First(each => path.EndsWith(each.suffix)).importer;
            var hint = type.GetMethod("GatherDependenciesFromSourceFile", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
            foreach (var first in (string[])hint?.Invoke(null, new object[] { path }) ?? new string[0])
                if (waiting.Contains(first))
                    TakeIn(first, waiting);
            var was = held.TryGetValue(path, out var before) ? before.importer : null;
            var importer = was ?? (AssetImporter)Activator.CreateInstance(type);
            var made = new Artifact { print = Print(path), importer = importer, number = ++s_Number };
            foreach (var each in Assembly.GetExecutingAssembly().GetTypes().Where(each => each.IsSubclassOf(typeof(AssetPostprocessor))))
            {
                var post = (AssetPostprocessor)Activator.CreateInstance(each);
                post.assetPath = path;
                post.assetImporter = importer;
                each.GetMethod("OnPreprocessAsset", BindingFlags.Instance | BindingFlags.NonPublic)?.Invoke(post, null);
            }
            importer.importSettingsMissing = false;
            var scene = Object.scene.Count;
            if (importer is ScriptedImporter scripted)
            {
                var context = new AssetImportContext { assetPath = path, made = made };
                scripted.OnImportAsset(context);
                if (Object.scene.Any(each => !made.objects.Contains(each)))
                    throw new InvalidOperationException($"{path}: {string.Join(", ", Object.scene.Select(each => each.name))} left lying about");
                Object.scene.Clear();
            }
            else
            {
                StandIn.Files.Read(path, importer, made);
                Object.scene.Clear();
            }
            foreach (var each in made.objects)
            {
                if (each.path != "" && each.path != path)
                    throw new InvalidOperationException($"{path} takes {each.name} away from {each.path}");
                each.path = path;
            }
            if (made.main is GameObject top)
                foreach (var each in top.All())
                    each.path = path;
            taken.Add(path);
            held[path] = made;
        }
    }
}

namespace UnityEditor.AssetImporters
{
    using UnityEngine;

    [AttributeUsage(AttributeTargets.Class)]
    public class ScriptedImporterAttribute : Attribute
    {
        internal readonly string ext;
        internal readonly int offset;
        public ScriptedImporterAttribute(int version, string ext, int importQueueOffset) { this.ext = ext; offset = importQueueOffset; }
    }
    public abstract class ScriptedImporter : AssetImporter { public abstract void OnImportAsset(AssetImportContext ctx); }
    public class AssetImportContext
    {
        readonly HashSet<string> m_Names = new HashSet<string>();
        internal AssetDatabase.Artifact made;
        public string assetPath { get; internal set; }
        public void AddObjectToAsset(string identifier, Object obj)
        {
            if (!m_Names.Add(identifier))
                throw new ArgumentException($"{assetPath}: two are called {identifier}");
            made.objects.Add(obj);
        }
        public void SetMainObject(Object obj) => made.main = obj;
        public void DependsOnArtifact(string path) => made.made[path] = AssetDatabase.NumberOf(path);
        public void DependsOnCustomDependency(string name) => made.custom[name] = AssetDatabase.custom.GetValueOrDefault(name, "");
        public void LogImportError(string message) => Debug.LogError(message);
        public void LogImportWarning(string message) => Debug.LogWarning(message);
    }
}

namespace StandIn
{
    using UnityEditor;
    using UnityEngine;

    public class Universal : UnityEngine.Rendering.RenderPipelineAsset { public override Shader defaultShader => Shader.Find("URP"); }
    public class HDRenderPipelineAsset : UnityEngine.Rendering.RenderPipelineAsset { public override Shader defaultShader => Shader.Find("HDRP"); }

    /// <summary>What Unity itself reads. The test has written beside each .fbx what is in it, in Unity's axes.</summary>
    static class Files
    {
        internal class Node
        {
            public string name = "", mesh = "";
            public int parent;
            public float[] place = Array.Empty<float>(), points = Array.Empty<float>();
            public bool bone, skinned;
            public string[] materials = Array.Empty<string>();
        }
        internal class Model { public Node[] nodes = Array.Empty<Node>(); public string[] clips = Array.Empty<string>(); }

        internal static void Read(string path, AssetImporter importer, AssetDatabase.Artifact made)
        {
            if (importer is TextureImporter picture)
            {
                made.main = new Texture2D { name = Path.GetFileNameWithoutExtension(path), srgb = picture.sRGBTexture,
                                            normal = picture.textureType == TextureImporterType.NormalMap };
                made.objects.Add(made.main);
                return;
            }
            var how = (ModelImporter)importer;
            var model = JsonUtility.FromJson<Model>(File.ReadAllText(path + ".stand_in~"));
            var name = Path.GetFileNameWithoutExtension(path);
            var objects = model.nodes.Select(each => new GameObject(each.name)).ToArray();
            var embedded = new Dictionary<string, Material>();
            for (var index = 0; index < objects.Length; index++)
            {
                var node = model.nodes[index];
                var place = objects[index].transform;
                if (node.parent >= 0)
                    place.SetParent(objects[node.parent].transform, false);
                place.localPosition = new Vector3(node.place[0], node.place[1], node.place[2]);
                place.localRotation = new Quaternion(node.place[3], node.place[4], node.place[5], node.place[6]);
                place.localScale = new Vector3(node.place[7], node.place[8], node.place[9]);
                if (node.points.Length == 0)
                    continue;
                var mesh = new Mesh { name = node.mesh, points = node.points };
                made.objects.Add(mesh);
                Renderer renderer;
                if (node.skinned)
                {
                    var skinned = objects[index].AddComponent<SkinnedMeshRenderer>();
                    skinned.sharedMesh = mesh;
                    renderer = skinned;
                }
                else
                {
                    objects[index].AddComponent<MeshFilter>().sharedMesh = mesh;
                    renderer = objects[index].AddComponent<MeshRenderer>();
                }
                renderer.sharedMaterials = node.materials.Select(slot =>
                {
                    if (how.external.TryGetValue(new AssetImporter.SourceAssetIdentifier(typeof(Material), slot), out var given))
                        return (Material)given;
                    if (!embedded.TryGetValue(slot, out var own))
                        made.objects.Add(own = embedded[slot] = new Material(Shader.Find("Standard")) { name = slot });
                    return own;
                }).ToArray();
            }
            var tops = Enumerable.Range(0, objects.Length).Where(each => model.nodes[each].parent < 0).ToArray();
            GameObject root;
            if (tops.Length == 1 && !how.preserveHierarchy)  // the one there is, called as the file
                root = objects[tops[0]];
            else
            {
                root = new GameObject();
                foreach (var each in tops)
                    objects[each].transform.SetParent(root.transform, false);
            }
            root.name = name;
            var levels = objects.Where(each => System.Text.RegularExpressions.Regex.IsMatch(each.name, "_LOD[0-9]+$")).OrderBy(each => each.name).ToArray();
            if (levels.Length > 1)
                root.AddComponent<LODGroup>().lods = levels.Select(each => new LOD(0.5f, new[] { each.GetComponent<Renderer>() })).ToArray();
            if (how.animationType != ModelImporterAnimationType.None)
                root.AddComponent<Animator>();
            made.objects.Insert(0, root);
            made.main = root;
            if (how.importAnimation)
                made.objects.AddRange(model.clips.Select(each => new AnimationClip { name = each }));
        }
    }

    static class Program
    {
        static object Told(GameObject what, Transform top)
        {
            var place = what.transform;
            float[] At(Vector3 at) => new[] { at.x, at.y, at.z };
            // A mesh's corners where they come to stand.
            float[] Laid(Mesh mesh) => mesh == null ? null : Enumerable.Range(0, mesh.points.Length / 3).SelectMany(each =>
            {
                var at = new Vector3(mesh.points[3 * each], mesh.points[3 * each + 1], mesh.points[3 * each + 2]);
                for (var up = place; !(up is null); up = up.parent)
                    at = up.localPosition + up.localRotation * Vector3.Scale(up.localScale, at);
                return At(at);
            }).ToArray();
            var light = what.GetComponent<Light>();
            var animator = what.GetComponent<Animator>();
            var controller = animator?.runtimeAnimatorController as UnityEditor.Animations.AnimatorController;
            var mesh = what.GetComponent<MeshFilter>()?.sharedMesh ?? what.GetComponent<SkinnedMeshRenderer>()?.sharedMesh;
            return new Dictionary<string, object>
            {
                ["name"] = what.name, ["position"] = At(place.position),
                ["forward"] = At(place.rotation * new Vector3(0, 0, 1)),
                ["points"] = Laid(mesh),
                ["materials"] = what.GetComponent<Renderer>()?.sharedMaterials.Select(each => each.path + ":" + each.name).ToArray(),
                ["solid"] = what.components.OfType<MeshCollider>().Select(each => new { each.convex, points = Laid(each.sharedMesh) }).ToArray(),
                ["light"] = light == null ? null : new { type = light.type.ToString(), light.intensity, light.range, light.spotAngle, light.innerSpotAngle,
                                                         color = new[] { light.color.r, light.color.g, light.color.b }, shadows = light.shadows.ToString() },
                ["states"] = controller?.layers[0].stateMachine.states.Select(each => new { each.state.name, ((AnimationClip)each.state.motion).loop }).ToArray(),
                ["children"] = place.children.Select(each => Told(each.gameObject, top)).ToArray(),
            };
        }

        /// <summary>Opens the project in the current folder, and does as each line it is given says: "look" (Unity looks
        /// about once), "draw URP" (or HDRP, or built-in). After each it writes what there is as one line of JSON.</summary>
        static void Main()
        {
            void Shaped(string name, string properties) =>
                Shader.all[name] = new Shader { name = name, properties = properties.Split(' ').ToHashSet() };
            Shaped("Standard", "_Color _MainTex _Cutoff _Glossiness _GlossMapScale _Metallic _MetallicGlossMap _BumpMap _EmissionColor _EmissionMap _Mode _SrcBlend _DstBlend _ZWrite");
            Shaped("URP", "_BaseMap _BaseColor _MainTex _Color _Cutoff _Smoothness _Metallic _MetallicGlossMap _BumpMap _EmissionColor _EmissionMap _Surface _Cull _AlphaClip _SrcBlend _DstBlend _SrcBlendAlpha _DstBlendAlpha _ZWrite _AlphaToMask");
            Shaped("HDRP", "_BaseColor _BaseColorMap _Metallic _Smoothness _MaskMap _NormalMap _EmissiveColor _EmissiveColorMap _AlphaCutoffEnable _AlphaCutoff _SurfaceType _DoubleSidedEnable _SrcBlend _DstBlend _ZWrite");
            foreach (var each in Assembly.GetExecutingAssembly().GetTypes().Where(each => each.GetCustomAttribute<InitializeOnLoadAttribute>() != null))
                System.Runtime.CompilerServices.RuntimeHelpers.RunClassConstructor(each.TypeHandle);
            for (var line = Console.ReadLine(); line != null; line = Console.ReadLine())
            {
                if (line.StartsWith("draw "))
                {
                    var how = line.Substring(5);
                    UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline = how == "URP" ? new Universal() : how == "HDRP" ? new HDRenderPipelineAsset() : null;
                    UnityEngine.Rendering.GraphicsSettings.lightsUseLinearIntensity = how != "built-in";
                }
                AssetDatabase.taken.Clear();
                Debug.said.Clear();
                EditorApplication.timeSinceStartup += 1.0;
                EditorApplication.update?.Invoke();
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    AssetDatabase.taken, Debug.said,
                    levels = AssetDatabase.held.Where(each => each.Key.EndsWith(".blenderlevel")).ToDictionary(
                        each => each.Key, each => each.Value.main is GameObject top ? Told(top, top.transform) : null),
                    models = AssetDatabase.held.Where(each => each.Key.EndsWith(".fbx")).ToDictionary(
                        each => each.Key, each => Told((GameObject)each.Value.main, null)),
                    materials = AssetDatabase.held.Where(each => each.Key.EndsWith(".blendermaterial") && each.Value.main != null).ToDictionary(
                        each => each.Key, each => new { ((Material)each.Value.main).values, ((Material)each.Value.main).keywords, shader = ((Material)each.Value.main).shader.name }),
                    pictures = AssetDatabase.held.Where(each => each.Value.main is Texture2D).ToDictionary(
                        each => each.Key, each => new { ((Texture2D)each.Value.main).normal, ((Texture2D)each.Value.main).srgb }),
                }));
            }
        }
    }
}
