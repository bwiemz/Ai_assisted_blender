// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace BlenderLink
{
    /// <summary>
    /// Takes in what Blender sends to this project. Blender puts a scene into a folder of its own under Assets/Blender;
    /// this has Unity look there whenever something new was sent, even while one is still in Blender. What is changed or
    /// added where a level is used stays, as with any imported model.
    /// </summary>
    [InitializeOnLoad]
    static class BlenderWatcher
    {
        public const string Home = "Assets/Blender";
        /// <summary>What materials and lights are made for: they are made anew when a project changes it.</summary>
        public const string Pipeline = "blender_link/pipeline";

        // In a level's folder, where Unity does not look: how often it was sent, and what is said here.
        const string Count = ".link/revision", Answer = ".link/engine.json";
        const double Every = 0.5;

        [Serializable]
        class Said
        {
            public int revision;
            public List<string> problems = new List<string>();
            public string editor = "";
        }

        static readonly Dictionary<string, int> s_Seen = new Dictionary<string, int>();
        static double s_Next;

        static BlenderWatcher()
        {
            if (!AssetDatabase.IsAssetImportWorkerProcess())
                EditorApplication.update += Look;
        }

        static void Look()
        {
            if (EditorApplication.timeSinceStartup < s_Next)
                return;
            s_Next = EditorApplication.timeSinceStartup + Every;
            if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling || EditorApplication.isUpdating)
                return;
            var sent = new Dictionary<string, int>();
            foreach (var folder in Directory.Exists(Home) ? Directory.GetDirectories(Home) : Array.Empty<string>())
            {
                var revision = Revision(folder);
                if (revision == 0 || (s_Seen.TryGetValue(folder, out var seen) && seen == revision))
                    continue;
                s_Seen[folder] = revision;
                if (Before(folder).revision != revision)
                    sent[folder] = revision;
            }
            if (Drawn() || sent.Count > 0)
                TakeIn(sent);
        }

        /// <summary>Whether the project is drawn another way than the last time.</summary>
        static bool Drawn()
        {
            var pipeline = GraphicsSettings.currentRenderPipeline;
            var now = pipeline == null ? "built in" : pipeline.GetType().FullName;
            if (!Directory.Exists(Home) || SessionState.GetString(Pipeline, "") == now)
                return false;
            SessionState.SetString(Pipeline, now);
            AssetDatabase.RegisterCustomDependency(Pipeline, Hash128.Compute(now));
            return true;
        }

        static void TakeIn(Dictionary<string, int> sent)
        {
            var heard = new List<string>();
            void Hear(string message, string stack, LogType type)
            {
                if (type != LogType.Log && type != LogType.Warning)
                    heard.Add(message);
            }
            Application.logMessageReceived += Hear;
            try
            {
                AssetDatabase.Refresh();
            }
            finally
            {
                Application.logMessageReceived -= Hear;
            }
            foreach (var each in sent)
                Tell(each.Key.Replace('\\', '/'), each.Value, heard);
        }

        /// <summary>Tells Blender what became of a revision.</summary>
        static void Tell(string folder, int revision, List<string> heard)
        {
            var first = Before(folder).revision == 0;
            var name = Path.GetFileName(folder);
            var said = new Said { revision = revision, editor = "Unity " + Application.unityVersion };
            foreach (var message in heard)
                if (message.Contains(folder + "/"))
                    said.problems.Add(message.Split('\n')[0]);
            var files = BlenderFiles.Read(folder);
            foreach (var file in files.files)
            {
                var type = AssetDatabase.GetMainAssetTypeAtPath(folder + "/" + file);
                if (type == null || type == typeof(DefaultAsset))
                    said.problems.Add(file + " could not be taken in: Unity's Console says why");
            }
            File.WriteAllText(Path.Combine(folder, Answer), JsonUtility.ToJson(said, true));
            foreach (var problem in said.problems)
                Debug.LogWarning("Blender Link: " + problem);
            if (first && said.problems.Count == 0)
                Debug.Log($"Blender Link: {name} is here. Drag {folder}/{name}.blenderlevel into a scene.");
        }

        static int Revision(string folder)
        {
            try
            {
                var lines = File.ReadAllLines(Path.Combine(folder, Count));
                return lines.Length > 0 && int.TryParse(lines[0], out var revision) ? revision : 0;
            }
            catch (IOException)  // not a folder of Blender's, or it is writing just now
            {
                return 0;
            }
        }

        static Said Before(string folder)
        {
            var path = Path.Combine(folder, Answer);
            try
            {
                return File.Exists(path) ? JsonUtility.FromJson<Said>(File.ReadAllText(path)) ?? new Said() : new Said();
            }
            catch (ArgumentException)  // not JSON
            {
                return new Said();
            }
        }
    }
}
