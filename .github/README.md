# BlenderAgent

Blender with tools for making things by asking: whole landscapes, towns, furnished rooms, characters with clothes and hair,
materials, light and camera. Use its buttons and sliders yourself, or tell an AI what you want and watch it work in your
scene.

![Hills with a wood, lakes and a road, built with the settings in the panel beside them](../doc/agent/img/guide_landscape.png)

- **[Download it](https://github.com/bwiemz/Ai_assisted_blender/releases)** for Windows, macOS or Linux. There is nothing to
  install, and a Blender you already have is left alone.
- **[First steps](../doc/agent/guide.md)**, with pictures: from the first building to a picture of a whole scene.
- **[Reference](../doc/agent/README.md)**: everything it can do, for people, for AI agents over MCP, and for scripts.

It is for artists and for makers of games: what you make can be checked for a game or a 3D printer, mended by a button, and
exported for Unreal Engine, Unity and Godot.

## Taking part

- [What does not work](https://github.com/bwiemz/Ai_assisted_blender/issues) belongs in the issues, with what you pressed and what you
  expected.
- [Building and testing it](../doc/agent/README.md#building-testing-installing) is in the reference. The toolkit is Python, in
  `scripts/modules/agent`, and each change is built and tested on all three systems.
- When you clone it, set `GIT_LFS_SKIP_SMUDGE=1`: Git LFS keeps Blender's large files elsewhere, and the clone fails without it.

## Blender

This is an unofficial build of [Blender](https://www.blender.org), the free and open source 3D creation suite. It is not made or
supported by the Blender Foundation, whose trademark Blender is. All of Blender is in it, and
[its manual](https://docs.blender.org/manual/en/latest/index.html) holds here too. Please do not send faults of this build to Blender's
developers.

Like Blender it is under the GNU General Public License, version 3; single files may have another one that fits it. See
[blender.org/about/license](https://www.blender.org/about/license).
