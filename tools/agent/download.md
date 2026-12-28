# BlenderAgent

Blender with tools for making things by asking: an AI assistant can model, light, check and render in it, and its panels let you do the same with sliders. It is an unofficial build, not made or supported by the Blender Foundation.

It keeps its settings in its own `portable` folder and leaves any Blender you already have alone.

## Start it

- **Windows** (10 or newer): unpack the whole `.zip`, then run `blender.exe`. Windows may say it does not know this program: choose *More info*, then *Run anyway*.
- **macOS** (Apple silicon): unpack the `.zip`, then run this once in the unpacked folder, because the app is not signed by a registered developer:

  ```bash
  xattr -dr com.apple.quarantine Blender.app
  ```

- **Linux** (x86-64, a 2024 or newer distribution: it needs glibc 2.39): unpack the `.tar.xz`, then run `blender`.

The panels are in the 3D view's sidebar (press N), under *Agent*. **New here?** The [first steps](https://github.com/bwiemz/Ai_assisted_blender/blob/main/doc/agent/guide.md) go from a first building to a picture of a whole scene.

**Walk through your scene:** *Play Your Scene* opens it as a small game. It takes Godot, a free game engine, which the panel gets for you if you agree.

## Use it with Claude

- **Inside Blender:** with [Claude Code](https://code.claude.com/docs/en/overview) installed, the *Chat* panel finds it, and the tools, by itself.
- **From Claude Code or another MCP client:** the server needs nothing else installed. From the unpacked folder:

  Windows

  ```bash
  claude mcp add blender-agent -s user -- "%CD%\VERSION\python\bin\python.exe" -I "%CD%\mcp_server\start.py"
  ```

  Linux

  ```bash
  claude mcp add blender-agent -s user -- "$PWD/VERSION/python/bin/python3.13" -I "$PWD/mcp_server/start.py"
  ```

  macOS

  ```bash
  claude mcp add blender-agent -s user -- "$PWD/Blender.app/Contents/Resources/VERSION/python/bin/python3.13" -I "$PWD/Blender.app/Contents/Resources/mcp_server/start.py"
  ```

## What it cannot do

- Cycles renders on the processor, and on macOS on the graphics card too. EEVEE uses the graphics card everywhere.
- Making a model from a picture needs Linux and an Nvidia card.
- The learned critic and the Unreal tools are not in it; they come with a build of your own (`tools/agent/install.sh`).

The source of each download is the commit its page names, under the GNU General Public License, version 3 or later.
