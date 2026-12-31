# First steps with BlenderAgent

In about half an hour: a building, a landscape with a village, a person in clothes of their own, light, a camera and a
picture. You need no experience with Blender. Everything works by buttons and sliders, and by asking an AI if you like.

- [Get it and start it](#get-it-and-start-it)
- [Find your way](#find-your-way)
- [A building](#a-building)
- [A landscape](#a-landscape)
- [A person](#a-person)
- [What they do](#what-they-do)
- [Materials](#materials)
- [Light, camera, picture](#light-camera-picture)
- [Ask for it](#ask-for-it)
- [Is it all right?](#is-it-all-right)
- [Into a game](#into-a-game)
- [When something is wrong](#when-something-is-wrong)

## Get it and start it

Download the file for your system from the [releases page](https://github.com/bwiemz/Ai_assisted_blender/releases). That
page also says how to start it on Windows, macOS and Linux, and what your computer needs. There is nothing to install,
and a Blender you already have is left alone.

## Find your way

![The window after starting, with the Agent tab open at the right of the 3D view](img/guide_start.png)

The large area in the middle is the 3D view. Its sidebar has the tools of this guide: point at the view, press **N** if
the sidebar is not there, and click the *Agent* tab on its edge. A click on a panel's name folds it open or shut.

| To | Do |
|---|---|
| Look round | Drag with the middle mouse button, or with two fingers on a trackpad |
| Move the view sideways | The same with **Shift** held |
| Go nearer or farther | Turn the wheel |
| See all there is | **Home** |
| Select something | Click it |
| Move, turn or resize it | **G**, **R** or **S**, move the mouse, click |
| Delete it | **X** |
| Take back the last step | **Ctrl Z**, on macOS **Cmd Z** |
| Save | **Ctrl S**, on macOS **Cmd S** |

New things appear at the *3D cursor*, the small red and white ring: **Shift** and the right mouse button puts it somewhere else.

**First, click the grey cube and press X.** Every new Blender file starts with it, and it would stand in the way.

## A building

Choose *Building* in the *Create* panel and press *Make Building*. Below, a panel *Change Building* has appeared, with what
this one can be:

![A building of four floors with a mansard roof, and the sliders that change it](img/guide_building.png)

Set *Floors* to 4 and *Roof* to *Mansard*: the building follows at once. The arrows beside *Seed* make another one of the
same kind. As long as it is selected its sliders are there, tomorrow too, and it keeps its place and its materials when
you change it.

The book at the top of *Create* opens this page. The other things there work alike: a town, a furnished room, a tree, stairs,
a bridge that follows a curve. What takes longer to make waits until you press *Update*.

### A town

- *Style* gives its houses, streets and squares the look of a place, such as *Mediterranean* or *Neon City*. Give one house
  the colours you like, select it and press *Save Its Style* under *My Styles*: then your style is in the list too.
- *Districts* lays it out as a real one: shops round a market, homes, a park, works at its edge. The panel *Districts* then makes
  one of them anew, or locks it, and leaves the rest alone.
- *Ruins*, with a house selected, lets it fall down as far as you say, with rubble and ivy. The last button there builds it up again.

## A landscape

Start a new file for it (*File > New > General*) and delete the cube. Open the panel *Landscape*, choose the land, its size,
how many rivers, lakes and villages, and press *Build Landscape*. It takes ten seconds to a minute.

![Hills with a wood, two lakes and a road, and the settings they were built from](img/guide_landscape.png)

At the top right of the view are four small balls that say how it is drawn. The first looks plain and is fast; the last one,
*Rendered*, shows light and shadow. The first time takes a while, because Blender prepares each material once.

- *Month* and *Hour*, further down, change season and daylight without building anew.
- *A Painted Map* lets you draw where mountains, water, woods and villages go.
- *One Part of It* makes a part anew and locks what you like.
- *Footpaths* lays paths to the falls, the summits and what you put there, with steps where it is steep. *Show Where One Can Walk*
  colours what a game's character cannot reach.
- *Landmarks* puts a castle, a temple or a lighthouse where one would stand, whole or in ruins; *Rock Formations* does so with
  arches, sea stacks and other rocks that such a land has.
- *What Grows on It* looks for plants that stand where they could not, as after you changed the ground, and puts them right.

This land was *Hills*, 400 m, with one village, two roads out and *Seed* 4.

## A person

In a new file without the cube, choose *Character* and press *Make Character*. That takes some ten seconds. *Change Character* then
has sliders for eyes, nose, mouth, body and more.

![A person with brown hair, a top and a skirt, and the sliders of the hair](img/guide_character.png)

Dress them while they are selected: choose *Clothes*, open *Clothes Settings*, set *Kind* to *Top* and press *Make Clothes*. Set it
to *Skirt* or *Pants* and press the button again, then make *Hair*. The clothes are sewn and draped on this body, so each person's
fit. There is a skeleton inside, and clothes and hair move with it.

### What they do

Click your person, open *People* and press *Go To*: then click where they shall go. They find their way round what is there.
*Sit On* and a click on a chair has them sit down, *Wave At* and a click on somebody has them wave. Each step comes after the
one before, and *Play* shows it.

![Two people talking in a living room, with what one of them does listed beside it](img/people.png)

To have them speak, type a line and press *Say It*. The first time, press *Set Up the Voices*: it says how much it downloads,
and asks first. The microphone beside the text records your own voice instead, and the lips move to that.
See [what else they can do](README.md#people-who-do-things-and-talk).

## Materials

Select something, open *Materials*, pick a picture and press *Put on Selected*. Sliders below change its colours, how worn it
is, and the dirt, moss or snow on it. *From a Photo...* makes a material of a picture of your own.

## Light, camera, picture

![A living room in the evening, with the moods and the suggested shots beside it](img/guide_shots.png)

1. Open *Light & Camera* and press a mood, such as *Golden Hour* or *Cozy Evening*. Its sliders change it.
2. Press *Suggest Shots*. It looks for good places for the camera and shows each as a small picture. Click one, and you
   look through the camera.
3. *Is It a Good Picture?* says what is wrong with what the camera shows, such as a tree that hides the house, and *Better Frame*
   turns the camera a little to mend it. It finds faults; whether the picture is beautiful is yours to say.
4. Press **F12** for the picture, and in its window *Image > Save As...* to keep it.

## Ask for it

![The chat, with a request and what was done](img/chat.png)

The *Chat* tab is above *Agent*. It needs [Claude Code](https://code.claude.com/docs/en/quickstart), and says so when it is not
there: install it, and run `claude` once in a terminal to sign in. Then say what you want as you would to a person who
sees your scene:

- "Make a small harbour town on a coast, seen in the early morning."
- "This roof is too flat, and give the house a balcony." (with the house selected)
- "Three crates and a barrel in front of the door, standing on the ground."
- "Make her hair shorter and the coat dark green."
- "Have the two of them sit down at the table and talk about the weather."

It works in the file you have open, tells you what it changed, and asks before it does anything outside of it. The
arrow beside your message goes back to how things were before it. To point at a part, select it, or press *Draw on the
Model* in the panel *Show the AI* and circle it.

Other AI programs can use the same tools: see [what the download's page says](../../tools/agent/download.md#use-it-with-claude).

## Is it all right?

Open *Check & Fix* and press *Check*. It lists what is wrong with the scene, worst first and in plain words: holes, faces
inside out, things that float, missing pictures. The button under each mends it, and *Fix All* mends what can be mended without
taking away something you meant. Say above what the scene is for: *Pictures*, *A Game* or *3D Printing*.

## Walk through it

Open *Play Your Scene* and press *Play*. A window opens in which you stand in your scene: **W A S D** walks, the mouse looks
around, **E** opens a door or picks something up, a click breaks a window or throws what you hold, **Esc** gives you the mouse
back. The first time it takes a minute. Change something in Blender and press *Update*, and it is there too.

This takes Godot, a free game engine. If you do not have it, press *Get Godot...* in the panel: it says how much it
downloads, and asks first.

If something opens, breaks or can be pushed that should not, or the other way round, select it and choose what it does in the
last row of the panel. See [how that works](README.md#playing-the-scene).

## Into a game

Blender's own *File > Export* writes FBX and glTF files, which every game engine reads. Engines cannot read Blender's
patterns, so first bake each material to pictures: *Pictures for a Game...* in the panel *Materials*. For Godot and Unity
the panel below does that for you.

**A whole scene, kept the same:** open *Send to Game Engine*, choose Unreal, Godot or Unity and a folder (for Godot and Unity your
project's), and press the button. The panel says what to do in the engine the first time. After that only what changed is sent,
by itself while you work if you tick *Send As I Work*, and what you did with it in the engine stays. Wood, stone and cloth
arrive in one colour first, and get their patterns a little later: the bar in the panel shows how far that is.
See [how that works](README.md#sending-a-scene-to-a-game-engine).

For Unreal Engine, Unity and Godot there is more: names, levels of detail, collision, light maps and scripts that put it together
in the engine. Ask for it in the chat ("export the crates for Unreal"), or read
[Engine export](README.md#what-the-toolkit-covers) in the reference.

## When something is wrong

| You see | What helps |
|---|---|
| No *Agent* tab | Point at the 3D view and press **N**. Still none: *Edit > Preferences > Add-ons*, and tick *Agent MCP Bridge* |
| *Make ...* cannot be pressed | You are in Edit Mode: press **Tab** |
| Things look grey | Choose the third or fourth ball at the top right of the view |
| It is slow, or the fans are loud | Choose the second ball while you work; make landscapes with less *Detail* and a smaller *Size* |
| You are lost in the view | Press **Home**, or click something in the list at the top right and press **.** on the number pad |
| A message about graphics when it starts | Update your graphics driver. If it goes on, it runs with another one and only draws slower |
| The chat does not find Claude Code | Start Blender again after installing it. If that does not help, say in the chat's panel where it is |

**To update**, download the new one and unpack it beside the old. Your settings are in the folder `portable`: copy it over (on
macOS it is inside the app, in `Contents/Resources`). **To remove it**, delete its folder: there is nothing else.

**Something is broken?** [Tell us](https://github.com/bwiemz/Ai_assisted_blender/issues), with what you pressed, what you
expected, and the file that *Help > Save System Info...* writes. Have a look at that file first: it names folders on your computer.

## By script

All of this is also there for Blender's *Scripting* tab:

```python
import agent

house = agent.create.make("BUILDING", {"floors": 4, "roof": "MANSARD"}, at=(0, 0, 0))
agent.create.change(house["object"], {"floors": 3})
agent.materials.make("MOSSY_STONE", {"moss": 0.4}, on=agent.create.make("ROCK", at=(12, 0, 0))["object"])
print(agent.checkup.look()["findings"])
```

`agent.docs()` lists all there is. The [reference](README.md) goes on from here, one subject after the other.
