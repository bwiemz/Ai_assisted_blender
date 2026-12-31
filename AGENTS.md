# For AI agents

This is BlenderAgent: Blender 5.4 with `agent`, a Python package that lets a model make game assets and
whole scenes and check them by looking. The rest of the repository is Blender itself. Everything of
`agent` is in `scripts/modules/agent`; [doc/agent/README.md](doc/agent/README.md) is the reference.

## To make something

**Drive Blender in one of two ways.**

- Over MCP, if your client has tools named `agent_*`: begin with `agent_hand_guide` for work by hand, or
  `agent_api_reference` for all the rest.
- With a script: `blender --background --python your_script.py`, with this build's own `blender`
  (`~/BlenderAgent/install/blender-5.4-agent/blender` once `tools/agent/install.sh` has built it, or the one
  in a [downloaded release](https://github.com/bwiemz/Ai_assisted_blender/releases)). A stock Blender lacks
  the native part, `_agent`.

**Start from what is ready, then change it.** Do not work out by trial what is written down:

| You want | Begin with |
|---|---|
| A landscape that looks like an anime-style game | `agent.hand.guide("valley")`: a finished river valley as five lists of steps that run as they stand |
| A character that looks like an anime-style game's | `agent.hand.guide("portrait")`: the step `figure` makes a finished young woman in your colours, with a skeleton, face and costume, in three seconds; the topic is a whole picture of her |
| Another kind of person: a man, a child, a crowd | `agent.docs("hero")` for a made one with a skeleton and a face, then `agent.hand.guide("character")` |
| A prop, a creature, clothes, anything drawn by hand | `agent.hand.guide()`, then the topic it names |
| A tower, a temple, a ruin to put into it | `agent.landmarks.make("CHAPEL", at=place, ruin=0.5)`: thirteen kinds; `agent.docs("landmarks")` |
| Large land, a city, a building, a room | `agent.docs("landscape")`, `"city"`, `"building"`, `"interior"` |
| To know what else there is | `agent.docs()`; `agent.docs("skin.bind")` for one function |

This script makes the valley and a picture of it, in two or three minutes on four processors:

```python
import json, re
import bpy
from agent import hand

bpy.ops.wm.read_factory_settings(use_empty=True)
view, *parts = (json.loads(part) for part in re.findall(r"```json\n(.*?)```", hand.guide("valley"), re.S))
name = hand.look(**view)["view"]
for part in parts:
    hand.do(part, view=name, draw=False)
hand.look(view=name, mode="LIT", grid=False, picture="/tmp/valley.png")
bpy.ops.wm.save_as_mainfile(filepath="/tmp/valley.blend")
```

With `"portrait"` in the place of `"valley"` it makes the character and her picture.

A picture of 1280 x 720 or 900 x 1200 pixels takes about 2 GB of memory beyond the scene, 1920 x 1080 takes 4 GB: run one Blender at a time, and draw a large
last picture in a new one, from the saved file.
`hand.places_at` and `hand.pixels_at` go between a picture's pixels and places in the world, for what you build yourself.

**Then look at the picture yourself**, name the one thing that is most wrong, mend it, look again. No
measurement here replaces that. A step that cannot be done says why and what it takes, and changes nothing.

## To change the code

- Tests: `python3 tools/agent/run_tests.py --only blender test_hand_valley` (a file of
  `tests/python/agent`, or several as `'test_hand*'`; without a name all of them, which takes long).
- `bash tools/agent/lint.sh` and `bash tools/agent/typecheck.sh <files>` must both be clean.
- A step of `agent.hand.do` is a function in `scripts/modules/agent/hand`, listed in `VERBS`, described in
  `verbs.md`, with an entry in `EVERY` of `tests/python/agent/test_hand.py`.
- Keep out of Blender's own sources: what `agent` needs of them is in `source/blender/python/agent`.
