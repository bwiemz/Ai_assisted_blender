// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using System.Linq;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

#pragma warning disable 0649  // what is read from JSON is never set here

namespace BlenderLink
{
    /// <summary>Reads a material Blender sent as one for the way the project is drawn: Built-in, URP or HDRP.</summary>
    [ScriptedImporter(1, "blendermaterial", -100)]
    class BlenderMaterialImporter : ScriptedImporter
    {
        [Serializable]
        class Look
        {
            public string format = "", name = "", blend = "";
            /// <summary>Linear colours.</summary>
            public float[] color = Array.Empty<float>(), emission = Array.Empty<float>(), repeats = Array.Empty<float>();
            public float opacity = 1f, roughness = 0.5f, metallic;
            public bool twoSided;
            /// <summary>Pictures, named from the level's folder on: of the colour (and what shows through), of the shape, of
            /// the metal and how smooth it is, and of what glows.</summary>
            public string @base = "", normal = "", mask = "", glow = "";
        }

        static Look Read(string path)
        {
            try
            {
                var look = JsonUtility.FromJson<Look>(File.ReadAllText(path));
                return look != null && look.format == "AGENT_MATERIAL" ? look : null;
            }
            catch (ArgumentException)
            {
                return null;
            }
        }

        static string Folder(string path)
        {
            return Path.GetDirectoryName(Path.GetDirectoryName(path)).Replace('\\', '/');
        }

        static string[] GatherDependenciesFromSourceFile(string path)
        {
            var look = Read(path);
            return look == null ? new string[0] : new[] { look.@base, look.normal, look.mask, look.glow }
                .Where(each => each != "").Select(each => Folder(path) + "/" + each).ToArray();
        }

        public override void OnImportAsset(AssetImportContext ctx)
        {
            var look = Read(ctx.assetPath);
            if (look == null)
            {
                ctx.LogImportError(ctx.assetPath + " is not what Blender wrote");
                return;
            }
            ctx.DependsOnCustomDependency(BlenderWatcher.Pipeline);
            var pipeline = GraphicsSettings.currentRenderPipeline;
            var shader = pipeline == null ? Shader.Find("Standard") : pipeline.defaultShader;
            if (shader == null)
            {
                ctx.LogImportError(ctx.assetPath + ": the project's render pipeline has no shader for surfaces");
                return;
            }
            var material = new Material(shader) { name = look.name, enableInstancing = true, doubleSidedGI = look.twoSided };
            Texture Picture(string file)
            {
                return file == "" ? null : BlenderLevel.Name<Texture>(ctx, Folder(ctx.assetPath) + "/" + file);
            }
            Paint(material, look, Picture(look.@base), Picture(look.normal), Picture(look.mask), Picture(look.glow));
            ctx.AddObjectToAsset("material", material);
            ctx.SetMainObject(material);
        }

        static void Paint(Material material, Look look, Texture colours, Texture normal, Texture mask, Texture glow)
        {
            var color = new Color(look.color[0], look.color[1], look.color[2]).gamma;
            color.a = look.opacity;
            var emission = new Color(look.emission[0], look.emission[1], look.emission[2]);
            var cut = look.blend == "MASKED";
            var clear = look.blend == "TRANSLUCENT";
            var repeats = new Vector2(look.repeats[0], look.repeats[1]);
            var smooth = mask != null ? 1f : 1f - look.roughness;  // a picture of it is times this
            Switch(material, "_ALPHATEST_ON", cut);
            Switch(material, "_NORMALMAP", normal != null);
            material.renderQueue = (int)(clear ? RenderQueue.Transparent : cut ? RenderQueue.AlphaTest : RenderQueue.Geometry);
            material.SetOverrideTag("RenderType", clear ? "Transparent" : cut ? "TransparentCutout" : "Opaque");
            Set(material, "_Metallic", mask != null ? 1f : look.metallic);
            Set(material, "_Cutoff", 0.5f);
            Set(material, "_Smoothness", smooth);
            Set(material, "_SrcBlend", (float)BlendMode.One);
            Set(material, "_DstBlend", (float)(clear ? BlendMode.OneMinusSrcAlpha : BlendMode.Zero));
            Set(material, "_ZWrite", clear ? 0f : 1f);
            if (material.HasProperty("_BaseColorMap"))  // HDRP
            {
                material.SetColor("_BaseColor", color);
                Lay(material, "_BaseColorMap", colours, repeats);
                Lay(material, "_NormalMap", normal, repeats);
                Lay(material, "_MaskMap", mask, repeats);
                Lay(material, "_EmissiveColorMap", glow, repeats);
                material.SetColor("_EmissiveColor", emission);
                Set(material, "_AlphaCutoffEnable", cut ? 1f : 0f);
                Set(material, "_AlphaCutoff", 0.5f);
                Set(material, "_SurfaceType", clear ? 1f : 0f);
                Set(material, "_DoubleSidedEnable", look.twoSided ? 1f : 0f);
                Switch(material, "_NORMALMAP_TANGENT_SPACE", normal != null);
                Switch(material, "_MASKMAP", mask != null);
                Switch(material, "_EMISSIVE_COLOR_MAP", glow != null);
                Switch(material, "_SURFACE_TYPE_TRANSPARENT", clear);
                Switch(material, "_DOUBLESIDED_ON", look.twoSided);
                // HDRP sets the rest itself. It is not in every project, so it is asked for by name.
                Type.GetType("UnityEditor.Rendering.HighDefinition.HDShaderUtils, Unity.RenderPipelines.HighDefinition.Editor")
                    ?.GetMethod("ResetMaterialKeywords", new[] { typeof(Material) })?.Invoke(null, new object[] { material });
                return;
            }
            var urp = material.HasProperty("_BaseMap");
            material.SetColor(urp ? "_BaseColor" : "_Color", color);
            Lay(material, urp ? "_BaseMap" : "_MainTex", colours, repeats);
            Lay(material, "_BumpMap", normal, repeats);
            Lay(material, "_MetallicGlossMap", mask, repeats);
            Lay(material, "_EmissionMap", glow, repeats);
            material.SetColor("_EmissionColor", emission);
            var glows = emission.maxColorComponent > 0f;
            Switch(material, "_EMISSION", glows);
            material.globalIlluminationFlags = glows ? MaterialGlobalIlluminationFlags.BakedEmissive
                : MaterialGlobalIlluminationFlags.EmissiveIsBlack;
            Switch(material, "_ALPHAPREMULTIPLY_ON", clear);
            if (urp)
            {
                Set(material, "_Surface", clear ? 1f : 0f);
                Set(material, "_AlphaClip", cut ? 1f : 0f);
                Set(material, "_AlphaToMask", cut ? 1f : 0f);
                Set(material, "_SrcBlendAlpha", (float)BlendMode.One);
                Set(material, "_DstBlendAlpha", (float)(clear ? BlendMode.OneMinusSrcAlpha : BlendMode.Zero));
                Set(material, "_Cull", (float)(look.twoSided ? CullMode.Off : CullMode.Back));
                Switch(material, "_METALLICSPECGLOSSMAP", mask != null);
                Switch(material, "_SURFACE_TYPE_TRANSPARENT", clear);
                material.SetShaderPassEnabled("DepthOnly", !clear);
            }
            else  // Standard draws only front sides
            {
                Set(material, "_Mode", clear ? 3f : cut ? 1f : 0f);
                Set(material, "_Glossiness", smooth);
                Set(material, "_GlossMapScale", 1f);
                Switch(material, "_METALLICGLOSSMAP", mask != null);
            }
        }

        static void Set(Material material, string property, float value)
        {
            if (material.HasProperty(property))
                material.SetFloat(property, value);
        }

        static void Lay(Material material, string property, Texture picture, Vector2 repeats)
        {
            if (!material.HasProperty(property))
                return;
            material.SetTexture(property, picture);
            material.SetTextureScale(property, repeats);
        }

        static void Switch(Material material, string keyword, bool on)
        {
            if (on)
                material.EnableKeyword(keyword);
            else
                material.DisableKeyword(keyword);
        }
    }
}
