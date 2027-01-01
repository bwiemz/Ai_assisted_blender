# The steps of agent.hand.do

A step is `{"do": verb, ...}`. Places are pixels `[x, y]` of the view, from its top left. Lengths are pixels of the same view.
Where a step takes `on`, it is an object's name; left out, the step works on what is under its first pixel. `"Hair*"` means all whose names begin so:
paint, gradient, surface, detail, slice, band, toon, place, sway and remove take it, or a list of names, and do each (one gradient runs over all of them).
`mirror: "X"`
does a step on the other side of the object too. What `on` or `onto` names is worked on as if it stood alone: things in front do not hide it.
Colours are `"#rrggbb"` as seen on screen, or `{"at": [x, y]}`: what the thing at that pixel is painted, to match it. How far off a new form is made:
where a step takes `depth`, a name (as far as the middle of that thing, so inside it) or a pixel (as far as its surface there), and `nearer` pixels from
there; left out, as far as what shows under its own pixels, and on empty ground as far as the middle of the view.

## sculpt
A brush stroke on a thing. `path` pixels; `brush` CLAY (build up), DRAW, INFLATE, SMOOTH, FLATTEN, SCRAPE, FILL, PINCH, CREASE, GRAB (drag from
the first pixel to the last), SNAKE_HOOK, NUDGE, LAYER, MASK; `width` 60; `strength` 0.5; `pressure` one number per path pixel, 0 to 1;
`invert` true digs in; `falloff` SMOOTH, SPHERE, ROOT, SHARP, LINEAR or CONSTANT; `on`; `mirror`.

## move
Take hold of a place, or of a whole line, and pull it, what is round it following softly. `from`, `to` a pixel each, or two paths that run the same way: the
lid, the brow or
the lips as they are, and as they should be (one point of a lid makes a dent, the line moves all of it); `width` 120, how much follows; `nearer` pixels towards
the viewer as well; `through` true takes the back along too (for whole limbs and silhouettes); `on`; `mirror`. For large soft changes: a nose,
a cheekbone or a lip is `detail` LOCAL and then `sculpt` DRAW.

## bend
Bend a limb at a joint, as an elbow or a knee: all of it past the joint swings round it. `at` the joint's pixel; `from` a pixel on the part that swings, such as
the
hand; `to` the pixel that one swings toward, or `turn` degrees `about` VIEW (above 0 is counter-clockwise as you see it), X, Y or Z; `width` how softly
(default: as wide as the
limb there); `with` names of what goes along: glove, cuff, sleeve; `on`; `mirror`.

## outline
Bring the edge of a thing to a line drawn beside it: the way to match a silhouette. `path` pixels where the edge should be;
`width` 120, how far in the form follows; `strength` 1; `smooth` false keeps corners; `on`; `mirror`. Says how far off the edge was and is.

## reshape
Give a thing another form with all its lines at once: a face, a leg, a boot. `lines` a list of `{"from": path, "to": path, "nearer": pixels}`: `from` where a
line is
now (left out: the thing's edge across from `to`, for a silhouette or a profile), `to` where it goes (left out: it stays there, for `nearer` alone), `nearer`
one number, or one for
each point of the line, towards the viewer. What lies between the lines follows evenly, with none of the dents that one `move` beside the other leaves; so give
the lines that must not change
too, in `stay` (a pixel, a line or several lines). `width` 200, how far out from the lines it is felt (the head's back stays while the face changes); `with`
names of what goes along, such as eyes, lashes and a fringe; `on`; `mirror`.
A profile from the "right", then the cheeks and the sockets from the front with `nearer`.

## detail
A finer mesh. `how` SUBDIVIDE (`times`; keeps shape keys and what drives them, so clothes can be given form once the figure is rigged), REMESH (even faces of
`size` pixels, joins what overlaps, keeps its paint), LOCAL (only within
`width` of the pixel `at`, faces of `size` pixels); `on` or `at`.

## clear
Bring one thing out of another that it passes through, in the pose the figure is in: hair out of a sleeve or a shoulder, a skirt off a thigh. `on` what gives
way, `of` what stays,
a name or several each: a lining, a hem or a trim goes with the cloth it lies on, so name them together; `lift` 3 pixels off it; `soft` 80, how far what is
beside goes along; `deep` 60, how deep in it may lie: what is deeper is left alone. A long piece, such as a lock, goes to
the side from which it is out soonest, all of it one way. `around` true for a skirt and what lies on it, all its layers in one step, `of` the body, the stockings and
the boots: it opens from the middle of the legs outwards, its waist stays, and a bent knee lifts the cloth instead of coming through. What a suit has under a skirt comes through it at the hips: do not clear the skirt of it, which pushes
its waist out over the belt; `faces` DELETE that strip of the suit, as nobody sees it. Look afterwards from the front and the back.

## tread
Press grass down around what stands in it: `on` what grows (any mesh of loose blades, as `coat` makes them; name all the kinds that grow there), `by` what
stands there: the shoes (not the whole figure), a wheel, a stone, the foot of a staff; `reach` 40 pixels, how far
from it blades still lean, a shoe's width or a little more; `flat` 0.9, how far those next to it lie down; `seed`. They bend away from it on all sides and lie
flat under it, each a little otherwise, and keep the shade of the hill. What grows there again later stands straight: tread last, once the pose is final.

## settle
Let cloth fall as it would: a skirt, a petticoat, coat tails, a cape or a hanging panel, drawn with its folds, comes down by its own weight, in the pose the
figure is in. `on` the cloths, the innermost first; `onto` what they
come to lie on: the body, the leg, the skirt below. Its lining, its trims and what is sewn on it go along by themselves (`with` names them instead, `[]` none; a
sash that lies on the crests of its folds alone goes along when named there). Held where it is sewn on: its top, or all of it within `held`, an outline of
pixels (what a belt lies on).
`keep` 0 to 1, how much shape of its own it has: 0 a thin cape, 0.35 a skirt, 0.4 a stiff panel, 0.6 the tails of a coat that swings out, 0.85 a petticoat,
which must hold the skirt out; `stiff` 0.8 against bending: 1 makes few wide folds, 0.3 many small ones; `wind` [across, down] or
[across, down, toward you] as shares of its weight: 0.1 to 0.3 brings the tails to life; `swept` likewise, in pixels: how far a wind has carried its lowest end
before it comes to rest, a third of its length for a coat that streams (its top stays, and it lies along the leg on the windward side; `wind` alone moves a coat
with a shape of its own little and curls its corners); `lift` 3 pixels off what is under it; `time` 2 seconds. How far it moved is told as `moved_px`;
`stretched` above 0.1 means it was drawn too small for what it lies on.

## draw
A form swept along a line: limbs, locks of hair, horns, ribbons, branches, cables. `path` pixels `[x, y]` or `[x, y, nearer]`;
`width` one number or several spread along it; `thick` towards the viewer, likewise (default from `section`); `section` ROUND, FLAT (a strap), LOCK
(a lock of hair, full in front and hollow behind), BRAID (three strands that cross, as wide in all as `width`; `finish` HAIR paints them), BLADE, RIBBON (one
sheet; `curl` bends it across); `ends` ROUND, POINT, FLAT or OPEN, or two
of them; `onto` true or a name lays it on what shows there, `lift` pixels off it, one number or several: a LOCK follows the form as far as it goes and hangs
down freely from
its edge, in front of what is there; with a `depth` too it goes just where it is drawn, and is only shaded as part of what `onto` names; `lean` turns it about
its line, in degrees, one or several;
`tips` with LOCK: one great lock that parts into so many (2 to 12), or how far along it each ends, from the left as it hangs ([0.8, 1, 0.9]); `part` 0.55 where
they part, one number or one for each gap;
`strands` with LOCK: so many thin ones beside it; `depth` a name or a pixel to be as far off as, `nearer` pixels from there; `steps`, `sides`; `smooth` false
keeps corners; `name`; `colour`; `mirror`.

## hair
A layer of hair in clumps, by their tips: a fringe, a side, the back. One lock to each of `tips`, from the parting or whorl `from` (a pixel, or a line across
which the roots stand). Neighbours share their border down to where they `part` (0 to 1 of their length, one number or one a lock; 0.6), so that no scalp shows.
`bend` sways each to the right (below 0 left), one or several; left out, they fall in soft waves of their own; `under` false leaves out the second, shorter
layer that fills the gaps; `lift` pixels off the head; `thick` 1;
`vary` 0 to 1 how uneven; `strands` so many thin ones beside each; `onto` the cap; `name`; `colour`; `seed`; `mirror`. It is one object with the head's own
round shading. Order: back, sides, fringe.

## form
A solid from its outline. `outline` pixels all round; `profile` ROUND (blown up like a cushion) or FLAT (a plate, `rim` pixels of
rounding); `thick` pixels in all (default: as thick as it is wide); `back` 1 the same behind, 0 flat behind; `cell` pixels, the size of its faces (what is small
is made of finer ones: a rib or a sill of a tower far off, half a pixel wide, has its form too);
`nearer`; `depth`; `smooth` false keeps corners; `name`; `colour`; `mirror`.

## block
A solid from its outlines in two views: how to start a head, a torso, a boot, a rock. `outline` pixels all round in this view (front);
`side` pixels all round in `side_view` (the name of a view from the right or left, had with the same `at` and `across`); in a view from the 'top', `outline` is
what is seen from above
and gives a foot, a shoe or a car its form lengthways; `square` 0 round
to 1 boxy across; `rows` 24 and `around` 24 rings and columns of faces; `smooth` false keeps corners; `name`; `colour`; `mirror`: draw one
half, from the middle round to the middle again, or a thing apart from it, such as a boot, to have two.

## revolve
A form turned on an axis: vases, columns, domes, hats, wheels. `profile` pixels down one side; `axis` two pixels (default: straight down
from the profile's innermost); `sides` 32; `deep` 0.6 squashes it front to back; `close` false leaves the ends open, for a collar, a
sleeve or a bell (default: closed, but open with `pleats`); `pleats` how many folds round it, for a skirt
or a cape, `fold` pixels deep at the far end, `vary` 0 to 1 makes them uneven in width, depth and where they begin, and round, as in falling cloth (0.5; pressed
pleats: 0; `seed`); `petals` 2 or more cuts its end into so many points,
`cut` pixels deep at the notches (default: a quarter of its length), `tip` 0 round scallops to 1 straight-sided points (0.4), `shift` 0.5 brings a notch before
you instead of a point: its edge
stays one clean line for a `trim` or a `rim`, and it goes with `pleats` too; without them each petal is round across, and `fold` is how far its sides lie in;
`hang` pixels that the under side falls at the far end, for a wide sleeve on a raised or level arm; `smooth`; `nearer`; `depth` (default: the middle of what
shows on the axis, so that it goes round it); `name`; `colour`; `mirror`.

## add
A simple solid, square to the world. `kind` BALL (even squares: good to sculpt), BOX, CYLINDER, CONE, PLANE, RING; `at` a pixel; `size` pixels,
one number, `[width, height]` or `[width, depth, height]`, or `metres` (all in the world, height upright, whichever way you look); `rest` true stands it on what
shows at the pixel; `cells` how fine; `nearer`; `depth`; `name`; `colour`; `mirror`.

## poly
Faces given corner by corner. `points` pixels `[x, y]` or `[x, y, nearer]`, or metres with `space` WORLD; `faces` lists of point numbers
(default: one face of them all); `on` adds them to a mesh, welding points that meet its own; `onto` lays the points on what shows; `depth` and `nearer` for all of them;
`smooth`; `name`; `colour`; `mirror`.
`faces` HULL: a solid round the points instead, all its sides plane (a stone, a crystal, a buttress of a cliff): the corners of its top, and `foot`, the height
in metres it goes down to, there `spread` metres wider; with `on`, one more solid of the same thing.

## band
A band right round a thing where you draw a line across it: belt, cuff, hem, collar, trim, hoop, bandage. It follows the form all round, back too, so never fit
a ring by eye.
`path` across it from side to side, two pixels, or more for one that dips (a V in front dips behind too); `width` 14; `thick`; `section` FLAT, ROUND (a cord) or
BLADE; `lift` off
it; `flare` how far the upper rim stands off, below 0 the lower one; `taut` true spans hollows as a belt does, else it goes into each fold; `on`; `name`;
`colour`; `mirror`.

## cloth
A cloth that hangs: cape, coat tails, scarf's end, banner, curtain, apron. `lines` two or more paths, each running the same way across it: the edge it is held
by first, then
where it passes, its hem last (`[x, y, nearer]` to billow); `folds` how many, opening toward the hem, `fold` pixels deep; `onto` the name of what it is held by
(or true): it then
lies over all that shows there, `lift` 6 off it. Draw it from the side you see it best from, a cape from the back. `depth`; `nearer`; `thick` 3; `seed`; `name`;
`colour`; `mirror`.

## pleat
Lay finished cloth in folds. A tailor cuts, borders and embroiders a cloth while it is flat and gathers it then: so make a skirt, a cape or coat tails as a
smooth `revolve` or `cloth`, cut, `trim`, dye and paint it, and `pleat` it last,
before the pose. Its edge stays one clean line and a pattern runs on over every fold; its lining, its trims and what is sewn on it go along (`with` names them
instead, `[]` none). `on` the cloths; `axis` two pixels, from where it is held to its end, in the middle it goes round
(default: down through its own middle); `depth` the name of what it goes round; `pleats` 12 for a full round, `fold` pixels deep at the end, `vary` 0.5, `seed`
as for `revolve`. Its faces must be small enough to show a fold: `sides` 20 to a pleat.

## trim
A strap or a cord along the open edge of a cloth, mitred at its corners: all of the edge nearest to one pixel, `path` `[[x, y]]`, or the stretch of it that a
longer `path` runs beside; or, with `rim` false, along `path` as drawn on a form: hems, piping, seams, a harness. `width` 10; `thick`; `section` FLAT, ROUND
or BLADE; `lift` off it. With `what`, one name or several in turn, a row of small things there instead: studs, tassels, lace, buttons, beads, a chain's links;
`count` or `apart` pixels;
`size` 1; `turn` degrees; `hang` true lets them hang down, false lays them square to it. `on`; `name`; `colour`; `mirror`. For one right round a thing `band` is
simpler.

## ridge
Raise a ground mesh into hills or mountains whose top follows a line drawn in the picture. `skyline` pixels; `away` metres from the viewer, or a
pixel of the ground to be as far as; `width` pixels from foot to foot; `sharp` 0 to 1; `rough` 0 to 1; `on` the ground; `seed`.

## land
Shape a ground mesh from any view. An `area` or a `path` of `width` 60; `by` metres up, or down below 0 (a lake's bed, a sunken path, a knoll), or `to` a pixel
of it: level with the ground there; `soft` 40 pixels over
which it goes over into what is round it; `rough` 0 to 1; `smooth` false keeps corners; `on` the ground; `seed`. From `view: "top"` a pixel is a place on a map.
`gravel` 0 to 1 says how rough all of the ground is close by, in LIT pictures: no texture of a land has room for its stones, and near the eye its paint is flat
(1 for a path or a shore one walks on). It may stand alone: `{"do": "land", "on": "Ground", "gravel": 1}`.

## rock
Hew a `form` or `block` that has about the right outline into rock. `on` one name or several; `kind` BEDS, MASSES, CRAGS or BLUFF. `size` 60 pixels, how large
the middle blocks are; `ledges`, `rough` (0 to 1, how uneven), `faces` in all; `seed`. Then `finish` ROCK, then `paint` with `where` FLAT for grass on its
ledges.
In LIT pictures the faces of what is hewn here and finished as ROCK are chipped: small planes in four sizes that catch the light, finer ones the nearer the eye.
They are in the picture only, not in the mesh or a render. On a wall that the sun only just grazes, low swells throw no shadows, so that it is one warm plane
and not torn into stripes.
MASSES: great rounded masses that lie in one another, each a few broad planes with worn edges and a corner gone here and there, few cracks: calm rock that reads
from far off, and the rock of a frame. `size` an eighth to a twelfth of its height; `ledges` 0 tall ones to 1 low ones, with more corners gone;
`strata` 0 to 1 lays beds through all of them, which step out and back at one height and fade in places; `rough` also leaves small stones on the ledges and in
the joints.
CRAGS: keeps the walls that were drawn, for the cliff the eye rests on. Each solid of the thing (`poly` with `faces` HULL and `on`, or `block`s and `form`s
after JOIN) is a buttress of its own, parted along its own walls by slanting joints: calm blocks beside broken ones, corners gone, narrow dark gaps, tops that
stay level to plant on.
`size` the middle block, a quarter to a third of a buttress across; `rough` how much is broken (0.75), `ledges` 0 upright blocks to 1 low ones. Several stones
drawn as solids of one thing are hewn and painted at once.
With CRAGS and BLUFF, whose walls stay as they are drawn, the answer names a wall that the scene's sun (step `light`) only grazes: turn it there and then, no
paint takes the streaks away.
BLUFF: the calmest, for rock that stands near or frames a picture. Each solid of the thing stays one mass and keeps its walls and its foot; nothing is parted.
Broad flat cuts, turned the same way in all of them, take its corners and leave a few great planes with crisp edges, and only here and there is a small piece
gone or a crack worn in. Their faces are chipped less in LIT, too.
`size` how wide a plane is, a third to all of a solid's width; `rough` 0.5 to 0.85 how much is cut, cracked and gone; `ledges` 0 to 0.3 shelves; `strata` 0.3 to
0.5 beds that dip one way and run on through all solids, as grooves and steps at uneven distances: they make one rock of many solids. What you draw is what you
get, so draw great masses that lie over one another.
BEDS: blocks that lie in layers, with flat sides that thin flakes came off, level tops to plant on, ledges, worn beds and broken corners; what could not stand
is left out. A cliff four to six blocks high also gets gullies from its top to its foot, blocks three times as large on the buttresses between them and small
ones in them, and keeps the outline you drew;
`ledges` 0 tall columns to 1 low slabs; `strata` 0 to 1, how much hard and soft beds run on through all blocks at one height, as in a real cliff.
With `size` about as wide as the thing itself it is one boulder, whatever the kind: a few broad sides, shoulders aslant, `ledges` where pieces are gone.

## cliff
Raise a whole cliff of rock in one step. `foot` a line drawn on the ground where it stands, `top` its skyline over that, high in some places and low in others;
the answer gives its `ledges`, pixels on level places that show, to plant on.
It stands as rock does: `tiers` 3 terraces, each set back from the one below, of `masses` 10 upright blocks of unlike widths with nearly level tops, one broad
piece gone from the corner of each, and only what reaches the sky slopes; blocks broken out of their rims, whose floors stay as ledges; crevices that run down
from a rim, swerve and close; chips along the long edges; what fell at the foot. `breaks` 16, `cracks` 3 (more of them are black slots), `chips` 40, `rubble` 8:
how many of each;
`lean` 0.05 how far a block may stand off the plumb: with much of it they are slabs that lean like boards; `colour`; `on` the ground; `name`; `seed`: try four
or five in CLAY, then the best two in LIT. No wall of it lies along the light of the scene's sun, so do the `light` first. Then `finish` ROCK with `moss`: each
plane gets one calm tone of its own. No `rock` on it: it is hewn. It is for cliffs in the middle distance and behind a nearer one, so that this does not end in
the sky; close by, its broad fronts are bare: there, three to five solids you drew, hewn with `rock`, were preferred to it.

## fir
Grow firs, each a tree of its own: a trunk that shows between boughs which stand apart, hang and are of unlike lengths, dark within and light at their tips, a
second darker layer behind them, a spike on top. `at` one or more points where they stand (60 at most), also beside the picture; `tall` 300, one height in
pixels or one for each; `wide` 0.34 of the height; `tiers` 19 of boughs; `bare` 0.1 of the trunk without any; `hang` 0.45, 0 level to 1 steep; `colours` four,
from the dark at a twig's root to its tip; `bark`; `detail` AUTO by the height in the picture (2 near: twigs with small fans; 1: fans; 0 far off: closed and
dark round a notched body, for sky that comes through a small tree makes yellow fuzz of it), or one of these for a film that comes closer; `on`; `name`;
`seed`. For a wood make four or five and `scatter` them; far ones `wide` 0.4, darker and cooler. For a film, `live` TREE lets the wind move them.

## tree
Grow broad trees and bushes, each its own: a trunk with roots that bends, limbs, and a crown of round clumps of unlike size with sky between them, each lit on
top and dark below, tufted with leaves. `at` one or more points where they stand (60 at most); `tall` 300, one height in pixels or one for each;
`kind` BROAD, or BUSH for clumps that lie on the ground; `wide` of the height (0.95; a bush 1.7); `clumps` 12: fewer are calmer; `bend` -1 to 1, the wind's
lasting lean to the picture's left or right; `bare` 0.3 of the height without leaves; `colours` GREEN, OLIVE, AUTUMN or BLOSSOM, or four of your own, from the
dark in a clump to its lit tips; `bark`;
`detail` AUTO by the height in the picture (0 far off to 2 near), or one of these for a film that comes closer; `on`; `name`; `seed`. One large tree at the
picture's edge, bushes at its foot and before what looks bare; `scatter` some for a wood. `live` TREE lets the wind move them.

## meadow
Let grass grow on all of a ground that shows and is level enough: tufts whose height goes up and down over many metres, with their ground's own colour at the
root, and lighter `tips` `#cdc56c`; near by as thick as a meadow is, farther off no thicker than one can see. So paint the ground first, in two or three patches
of green and straw, and look with the picture's own view.
`on` the ground (else the one that shows most); `area` an outline that keeps it to a part; `tall` 0.35 metres; `much` 1, 0.02 to 4; `long` 0.3, how much of it
lies under swaths of long pale stalks; `flowers` a colour or several, near by with petals and a heart; `blooms` 0.3, how much of it they grow on, in companies of one colour; `bare` a path, or
several, where none grows, and `bare_width` 60 pixels as for `paint`: the same path and width as the road painted there; `name`; `seed`. After the `river`, the
`rock` and the trees; to change it, delete it and let it grow again.

## water
Fill a hollow of a ground with water. `at` a pixel of its shore, not of its bottom; `rise` metres higher or lower than the ground is there (-0.5 leaves a bank);
`colour` where it is shallow,
`deep`, `foam`; `clear` metres of water at which a third of its bed is left to see (LIT: the real one, with its stones, in its own light and shade, tinted the
more the deeper it lies); `shore` metres that foam is wide, `surf` 0.3 how much of the shore has any (1: a sea's, 0: none);
`mirror` 1, how much of what it mirrors is seen (0.6: it keeps its own colour; up to 3: more sky than in nature; 0.15: clear and coloured under an evening sky);
`sheen` 0, how much of the glow over the horizon lies on it far off, up to 1 (from above it mirrors the sky high up, which is grey in the evening; the glow ends
where one looks more than 15 degrees down into it, but under a low sun comes on towards you as a lane of gold in bands; it does not need `mirror`); `ripples` 1,
how much it is ruffled: 0 is glass, 0.2 to 0.3 a river seen from a hill, for sparks and lines all over a narrow strip are gravel; `flow` a line drawn along a
river, from where it comes: sky and water lie in long streaks that go with it, and foam drifts that way from what stands in it, the farther the larger that is;
`rapids` places where a river with a `flow` runs white over its bed, `[[x, y, pixels round it], ...]`: right behind boulders or over a step, for white water in
the open has no cause and is a blot;
`on` the ground; `texture`; `name`; `seed`. LIT mirrors in it, breaks it in foam round whatever stands in it now (not round what grows: reeds, grass),
wets stone and sand just above it, `shore` wide, and lays the path of a low sun on it, in small sparks, thick here and thin there. What stands far from it is
mirrored as a soft smear, sharp only at its foot (with `ripples` 0 all of it is sharp), and the steeper you look into it, the more it has the hue of the sky
high up: gold and cool lie side by side in dashes, few and far between towards you, never mixed to mud. Seen from high up it shows its own colours, and mirrors
where it is calm; a bright sky shows even then, a dark rock hardly.

## bank
Give a water a bank: a strip along its shore as fine as this view shows, for a ground is made of squares metres wide. Bars of gravel run out flat under the
water in the inner bends, bare earth stands in the others, pebbles of three sizes lie on both,
and at its upper edge it goes over into the ground's own colour and light. `water` its name, if there are several; `on` the ground; `width` 2.5 metres of dry
bank; `bars` 0.4, how much of the shore has gravel; `stones` 0.6, how thick pebbles lie, in groups above the water; `vary` 0.5, how uneven its width is, 0 a
strip of one width to 1 bars twice as broad and long stretches where the grass runs down to the water; `colour` of the gravel, `earth`;
`grass` 0.5, how much the meadow comes down over its upper edge, with a tuft here and there on the bare earth: an object of its own, `... grass`; `area` an
outline that keeps it to a part; `name`; `seed`. Where the sun does not reach, its earth is painted warm, for the blue light there makes grey cloth of it: so
put up cliffs and trees, and the `light`, before it.
Lay it in the view of the picture, after the `water` and the `land`: only what shows gets one. To change it, delete it and lay it again.

## river
Let a river run through a ground: its way is levelled, a bed with a channel and shelves is cut into it, water fills it and flows, and both its shores get a
`bank`. `path` its middle, from where it comes to where it goes, drawn on the ground as the view shows it; to run out of the picture it goes on past its edge.
`width` 8 metres on the ground (not pixels), one or one for each point, so that it grows narrow with the distance by itself;
`deep` 1.6 metres; `cut` 0.6, how far under its lowest shore the water stands; `slope` 0.35, how steep the land comes down to it; `colour` of the shallows,
`below` of the deep; `clear`, `mirror`, `sheen`, `ripples` 0.3 as `water` has them; `bank` false leaves the shores bare; `grass` 0.6 on them; `on` the ground;
`name`; `seed`. It parts the ground's squares along its way until they are fine enough. Says `middle`: pixels on its water, for boulders.
From an eye 6 metres up or more it shows as a band that winds; from 2 metres a bend near by hides the rest. After the cliffs beside it, before what grows.
`undo` takes all of it back.

## fall
Water that falls over a cliff. `path` from its lip down to where it lands (drawn from above the rock's edge, it begins at the edge; `lip` in the answer says
where: set stones and grass on both sides of it, as where a stream comes out); `width` 40 pixels, or several along it; `on` the cliff: it begins along the
rock's edge where that is in sight, follows the rock, breaks white over each step of a stair, and springs off what stands out;
`colour`, `deep`: each one colour or a list from the lip down, warm in the sun and cool in the shade below; `strands` 26, how many threads it is made of: one
sees the rock between them and through them, so 8 is a trickle and 60 nearly whole; `foam` 1, the spray that flies up where it lands (0: it lands nowhere and
ends in threads, as before a next piece), and `mist` 1, the fine water that drifts over that, both in LIT pictures (0 to 3; on a ledge half way down 0.2 to 0.3,
or a cloud hides the ledge); `name`; `seed`. It casts no shade, is mirrored, and is dull where the sun does not reach it. After the `water` it lands in, which
it then churns up.

## faces
Work on faces. Choose them with `at` pixels, `area` an outline, `path` a stroke of `width` 20, or `all` true; then `grow` rings more
(or fewer, below 0), or `like` FLAT (all that lie flat with them) or ISLAND (all joined to them); `through` takes the hidden ones too.
`op` EXTRUDE (`by` pixels out, or `to` a pixel; `times`, `scale` of the new end; `each` face by itself), INSET (`by`), SCALE (`scale`), DELETE (with shape keys
too, which the others would break),
COVER (a new sheet over them that ends just where `area` is drawn, `by` 4 pixels off, `name`, `colour`: a sleeve, a stocking, a bodice; `taut` 0 to 1 draws it
smooth over what is under it, as cloth and not as skin; `open` an outline or several that it leaves free on the side turned to you, cut just there: a coat's
front, a neckline, a slit; then `surface` SHELL for its thickness; on a posed figure it lies where the limb is now and is tied to it, one side at a time),
SEPARATE
(the chosen faces become a thing called `name`),
DISSOLVE, SUBDIVIDE (`times`), SMOOTH, FLAT, FLIP, COLOUR (`colour`); `on`; `mirror`. Each step finds its faces anew: after an EXTRUDE towards you
the same pixel is on the new end, and after one to the side maybe on another face.

## edges
Work on edges. Choose them with `path`, a line drawn along them (`near` 8 pixels; `loops` true takes their whole loops), `sharp` all that turn more than so
many degrees, or `all` true; `through` the hidden ones too; `on`. `op` BEVEL (`by` pixels, `pieces`), LOOP (a new loop across the edge under the path, `times`),
CREASE (`amount`), SHARP,
SEAM, CLEAR, DISSOLVE, COLLAPSE, FILL (the hole they go round), EVEN (draw the open edge of a cloth smooth, as a tailor lays the edge of a coat flat: waves
shorter
than `by` pixels, 60, go out of it, and the folds run out over half as much beside it. `path` as for `trim` `rim`: one pixel is all of the edge, a line the
stretch it runs
beside, whose ends stay: end it at a corner, or it rounds that). Do it before the `trim` and the `settle`: a trim follows every ripple of the edge it is on.

## slice
Cut a thing with one straight line, straight through. `path` two pixels; `keep` BOTH, LEFT or RIGHT of the line as it is drawn; `close` fills the cut; `on`.

## surface
The surface of a whole thing (`on`, or `at` a pixel). `op` SMOOTH (`angle` 40: sharper edges stay sharp), FLAT, SUBSURF (`levels` 2, live),
SHELL (`thick` pixels, live), MIRROR (`axis`, live), APPLY (what is live), RELAX (evens out lumps, `times` 5 rounds, without shrinking),
UNWRAP (`texture` 2048, the size it is laid out for), and to finish a sculpted or fused form, REDUCE (to about `faces` 5000 triangles, most where the form
bends) or QUADS (to about so many four-sided faces in even rows, for what will bend); `mirror` "X" makes both sides alike. All three keep its paint.

## merge
Put forms together. `op` JOIN (one object; pieces keep their outlines in TOON), FUSE (one skin, faces of `cell` pixels, `smooth` rounds), CUT (take the others
out of it), INTERSECT; `on`; `with` names;
`keep` true leaves the others standing. CUT and INTERSECT want closed solids, but these may be of many pieces that stand in one another, such as a wall of
stones: each is cut by itself. What a cut lays open has the thing's own material.

## paint
Colour on a surface, into its texture (made and unwrapped if there is none) or its vertices. One of `path` (a stroke), `area` (an outline to
fill) or `all` true; `colour`; `width` 30, or several spread along the path; `hardness` 0.7; `opacity` 1; `pressure`; `taper` true thins both ends; `softness`
pixels an area's edge fades over;
`blend` MIX, MULTIPLY, SCREEN, OVERLAY, ADD, BLUR; `grain` 0 to 1 breaks it up like a dry brush (`grain_size`); `where` UP, FLAT (level places only), DOWN,
SIDE, CAVITY or EDGE only;
`dabs` makes a stroke of separate round dabs of many sizes, thrown that share of the width to its sides (0.2 to 0.6: leaves, moss, pebbles, freckles; `dab`
pixels, how large, where the stroke is wide; `seed`);
`facing` degrees, such as 60: only what is turned no further away from you, so that nothing smears round the side (with `all`: every wall turned to you, hidden
ones too, such as the shaded sides of rock before the sun); `spill` true lets a stroke's width
run on over parts in front of or behind the one its line is on; `through` paints what is hidden too, straight through to the back;
`rim` true paints a border along the open edge of a cloth, `width` pixels into it and as wide everywhere on its folds: all of the edge nearest to one pixel,
`path` `[[x, y]]`, or the stretch that a longer `path` runs beside; `inset` pixels, how far in from the edge it begins (a fine line inside a band);
`into` AUTO, TEXTURE, VERTICES; `texture` pixels wide (by itself as fine as this view and the thing's size need); `own` true first gives it a copy of a picture
that other things are painted in as well, such as two eyes; `smooth` false keeps corners; `on`; `mirror`; `seed`.

## sky
A sky behind everything, to paint on. `colours` from the horizon up to overhead: one or more, or `[share, colour]` pairs (0 the horizon, 1 overhead); `strength`
1, its light
in a render; `texture` 4096 (8192 for a picture 1920 wide, with 6 GB of memory free or more). It shows in views with perspective. `sunward` two or more
`[degrees from the sun, colour, how much of it 0 to 1]`, from the sun outwards, the last with 0: the sky's other colours round the sun of `light`, which is set
first.
A low sun has a wide warm side and a cool one away from it: `[[0,"#ffd596",1],[16,"#f3b88c",0.85],[40,"#e8a98c",0.12],[58,"#e0a090",0]]` over `colours` that go
from rose to slate. Then `paint` and `gradient` with `on` SKY, or whose first pixel is on the sky, paint it: a sun, stars, haze.
`drifts` true keeps the clouds that are painted on it from then on (`cloud`) apart from it: in a film the wind takes them along, and they change as they go.
Pictures of one moment look the same.

## cloud
A cloud painted on the sky, lit from where the scene's light stands: first `light`, then `sky`, then clouds, those farthest off first. `kind`
CUMULUS: a cloud with a body, through which the light is followed, along its `path` (it may begin and end beyond the picture) and `width` pixels wide, one or
several along it; `much` 0 scraps to 1 closed (0.6); `lump` 0.05 to 1, how large its largest forms are for its width (0.35; 0.6 for a small flat one);
`crisp` 0 round to 1 broken up in places along its edge (0.7; 0.4 is calm); `melt` 0 to 1, how far its shaded side, and its foot most of all, melts into the
sky behind it (0.4). Its light gathers on the side of the sun, and with a warm `colour` it goes over peach and rose into the `shade`: give it a full gold
(`#ffce88`), not cream, and a violet `shade` (`#74749a`). Try five or six `seed`s and look at each in FLAT, with `undo` between them: one in four is good.
BILLOW: heaps on a flat foot, `path`, or WISP: thin streaks high up, both `high` pixels, one number or several along it, so that it has a tower and low ends.
SWEEP: a torn bank that streams along its `path`, `width` pixels, one or several along it, `much` 0 to 1 how closed it is (0.55), bright on the side of the sun:
three or four of them from the picture's edges towards one place, narrower the nearer to it, a thin veil (`opacity` 0.45) behind them.
`colour` where the sun reaches it, `shade`; `opacity`; `seed`. One large cloud, two or three small ones, much of the sky clear.

## mist
Mist in the low places of a land, in LIT pictures with perspective. `at` a pixel of the land as high as it reaches, or `level` in metres; `fade` 12 metres over
which it thins out above that; `half` 260 metres of it that take half of a colour; `patches` 0 even to 1 torn into banks (0.6), `size` 90 metres each; `clear`
metres from the eye that it leaves free, so that the near ground keeps its colours;
`colour` (left out: the air's); `seed`; `name`, for more than one; `off` true. What is left out stays as it was. Trees, piers and rocks that rise out of it part
the depths.

## camera
Leave the view of this `do` in the file as the scene's camera, with the picture's size as the render's: whoever opens or renders the file sees what the
picture shows, and `look` with `view` "camera" shows it again. `name` Camera; one of that name moves. A finished picture is that of `look` in mode LIT, drawn
by this toolkit. EEVEE, which a new file is set to, renders nearly the same: sun, shade, sky, haze, glow and toon materials, but not what a step says is in
LIT pictures only. Cycles shows plants and glowing things dark.

## light
The light of the scene, in the pictures of mode LIT, in the file and in a render with EEVEE (`camera`). `side` 35 degrees round from behind you to the right
(below 0 to the left) and `height` 45 up, or `at` the pixel of the sky where the sun
stands; `colour`; `strength` 1; `shade` what is left of a colour in the shade; `haze` metres at which air has taken half of a colour (a valley 400 to 1000; 0
none), `haze_colour` (left out: the sky's); `glow` 0.25;
`cast_side` and `cast_height`, degrees as for `side` and `height`: the light comes from there instead of from the sun one sees, as in games, whose shadows are
seldom longer than three times what casts them (`cast_height` false: from the sun again);
`soft` 1.2, how wide the sun is in degrees: a shadow is crisp where a thing stands and softer the farther it falls (0: crisp all along; the real sun 0.5; hazy
evening 2 to 3);
`fill` 0 to 1, a second, weak light in the shade, from `fill_side` degrees (-90, the left) and `fill_height` (38), that parts the planes of rock which the sun
does not reach (stone most, plants by halves, clothes not at all);
`fill_colour`, the glow of the sky on that side (false: none): a warm one, a `fill_height` of 20 and a bluish `shade` give rock before a low sun warm planes
against cool ones;
`shadowless` names of things that cast no shadow (`Table*` for several, `[]` for none): a landmark before a low sun lays half a valley in the dark. Such a thing
has no shadow on itself either;
`vivid` 0 to 1, stronger colours in the end; `clouds` 0 to 1, how much of the land lies in the shadow of clouds (0.35 parts a wide green; in LIT pictures only),
`cloud_size` 60 metres, `cloud_dark` 0.8, how much of the sun one takes, `cloud_seed` where; `sunlit` and `shaded`, lists of `[x, y]`, `[x, y, wide]` or `[x, y,
wide, long]` in
pixels: there the clouds part, or one stands before the sun, whatever the seed (`[]` for none), with soft borders; `long` is how many times farther it reaches
along the way the sun shines (1 to 50; 9 for a streak of low sun on the ground near by);
for a sun in the picture, in LIT pictures only: `beams` 0 to 1, light that streams past what stands before it (0 at first; 0.5 is plain to see), and `rim` 0 to
2, the bright edge it gives to what stands against it, on the side towards it (0 at first; try 0.8), `rim_width` 1, a line, to 6 (3 is a band; far things keep a
narrower one: on a figure it is a share of the whole figure, 0.8 % of it at 3, so that it never swallows a hand; on what is not worn it is broad in some places
and thin in others);
`bind` 0 to 1, how much of the scene's `shade` lies on what has a toon look, which knows its own shade alone (that is then a third deeper as well, and what a
figure wears by another third, white cloth and pale hair most, in two tones, one for what faces the sky and one for what faces the ground; its skin, that is
what has a face, keeps more than half of its own warm shade), how golden the `rim` is on white cloth, how far a sun behind a figure creeps round its sides, how
much warm light the ground throws up under an arm and a skirt, and how dark the ground is round its feet (0 at first; 0.85 before a low sun, or a figure looks
cut out and laid upon the picture); `off` true. What is left out stays as it was.

## gradient
A run of colours over all of a thing, or an `area` of it. `from`, `to` pixels; `colours` two or more, or `[share, colour]` pairs; `round` true runs
outwards from `from`; and `opacity`, `blend`, `grain`, `grain_size`, `where`, `facing`, `through` (true here, unless there is an `area` or `facing`), `smooth`,
`softness`, `into`, `texture`, `own`, `on`, `mirror`, `seed` as for paint.

## toon
The toon look as part of the things themselves: a material with two bands of light and a drawn outline, in the file, in a render and for a game engine. Until
then, TOON is only a way
of looking. `on` one name or several (`"*"` is everything); `width` pixels of the outline (default 2 mm on a person); `line` its colour; `shadow` what shadows
are tinted with; `soft` 0 to 1, the
edge between light and shadow; `rim` 0 to 1, a light rim; `off` true takes it away. You can paint on afterwards. A thing of several colours gets them in one
picture: `texture` is its width, by
default as wide as those it had, or fit for its size.

## finish
What a thing is made of: its toon look, set and painted as studios do it. Darker corners, light worn edges, the shadow's own tint, a line in a deep tone of the
colour, and the shine of its kind. `on` one name or several; `kind` SKIN, CLOTH,
SILK, LEATHER, METAL, GEM, HAIR (with a ring of light), ROCK, GLOW (shines of itself: runes, falling water), SHEER (thin over skin, `under` its colour);
`corners`, `edges`, `shine` 0 to 1; `part` a colour: only what is
painted so, for a dress with gold on it; `ring` -1 to 1, how high the light on hair lies, a band with teeth; `line` a colour and `width` pixels of the outline
in this view: from nearer by it is wider, from far off one pixel, so tell it in the nearest view there will be of a face, where 1 or 2 are enough;
`shadow` a colour;
`even` 0 to 1, how much of the small folds the border of the shade leaves out (cloth 0.7); `cast_on` 0 to 1, how much the shadows of other things show on it in
LIT (cloth 0.3, hair 0.25, skin and
stone 1): a costume is shaded by its own form, or it is all blots; `sheer` metres that the sun shines through it in LIT (a figure's hair 0.05, a thin sash or
hem 0.03; 0 none): with the sun behind her, thin locks, tips and hems glow in their own colour, and the head does not; `throws` metres that the light of GLOW
reaches in LIT pictures, in its own colour, on the stone, the cloth or the hand beside it (a lantern 2 to 4, a window of a tower far off 6 to 12): what shines
and lights nothing looks stuck on. The folds of CLOTH, SILK and LEATHER, such as the `pleats` of a skirt, are painted dark in their depth, so give them real
depth. SKIN on a face with a shadow map (from `agent_create`) draws that anew, for the form it has now: do it after every `reshape` of a face. After the flat
colours, instead of `toon`. JOIN many small things of one kind first. `moss` for ROCK, what grows on its level places: how much, 0 to 1, or a colour. ROCK keeps
the colour the stone was painted, darker below and in its cracks, a little greyer in places; what is turned from the sun takes the hue of the `shade` of `light`
on top of that, so paint stone that is to look warm warmer than you want to see it.

## figure
A finished figure to begin with, in one step: a young woman in a costume of many layers, with face, hair, clothes, materials and a skeleton, as this toolkit's own
picture shows her; nothing on her still has to be drawn. `at` the pixel of the ground she stands on (left out: where the world begins), facing you; `turn`
degrees to her left; `metres` 1.76 tall; `on` the ground to stand on where another thing shows at that pixel; `name`. What makes her someone else:
`colours` a palette, NIGHT, EMBER, FOREST, ROSE, FROST, DUSK, RAVEN or SAND, or a colour for each part, those left out from the palette: `{"palette": "DUSK",
"main": "#4a3568", "light": "#efe8f2", "metal": "#b48ca0", "gem": "#e05a7a", "hair": "#4c3c5c", "tips": "#9a6ab4", "eyes": "#8a5ac0", "skin": "#fdebe0"}`;
folds, patterns, shade and lines go with them. One garment can have its own: `"GLOVES": "#5a1418"`, and so TOP, SLEEVES, NECK_BOW, BELT, SKIRT, PETTICOAT, PANEL,
COAT, SASHES, STOCKINGS, BOOTS and HAIR_BOW. `hair` LONG, SHOULDER or BOB; `skirt` SHORT, KNEE or LONG; `mood` CALM, SMILE, JOY, SERIOUS, SAD or SURPRISE;
`stance` any of `pose`, or REST, as she was built, arms held off, to draw clothes on her; `without` a list of COAT, SASHES, PANEL, PETTICOAT, BELT, NECK_BOW,
HAIR_BOW and HAIRPIN.
After it `pose` her as any other: hair and skirt follow by themselves, and need neither `hang` nor `clear`. Each part is a mesh of its own, `Name_Skirt`,
`Name_HairBack`, listed in `wears`, and every step works on it. Under the clothes there is no skin, so bodice, sleeves, gloves, stockings and boots stay on.

## pose
Pose a figure that has a skeleton; what it wears is tied to the skin under it and comes along, so dress it first (the skin under tight clothes is then left out,
so it cannot come through; a skirt hangs from the hips and goes with a leg only as far as that swings). `stance` STAND, POISE, PONDER (a hand beside the cheek), GREET (a hand up), READY, WALK, CAST, LEAP, SIT or
KNEEL; then `at` a pixel on a hand, a foot, the head or the
hips and `to` the pixel it goes to, `[x, y]` or `[x, y, nearer]` (`nearer` pixels towards you, also on its own for a push straight at you); `toward` a pixel the elbow or knee of that limb points at; for a hand `fingers` the pixel they
point at and `palm` the one it faces: places
in the picture like `to`, not steps from the wrist, `[x, y]` or `[x, y, nearer]` than the wrist (a hand on the hip: `fingers` past the belly, `palm` on the
body, `hands` RELAXED), or `holds` a thing it takes hold of, a staff, a hilt, a rope: put that where it is to be first, then `at` the hand and `to` a pixel on
the thing (default its nearest place);
the hand turns to it, each finger closes until it touches and the thumb goes over the front, and it tells which are `touching`. It is not tied, but a later
`pose` takes it for clothing unless `wear` says what to tie (`[]` nothing). `turn` parts by their motions, such as `{"forearm_l": ["flex", 40], "head":
[["twist", 15], ["tilt", 5]]}`;
`hands` OPEN, RELAXED, GRACEFUL, SPREAD, FIST, GRIP, POINT or PEACE, or `{"L": ..., "R": ...}`; `wear` names to tie, where it does not find them; `stiff` names
that keep their shape at a joint, such as metal or a boot's cuff, those of a list in the list as one piece: `[["Cuff", "CuffRim", "Sleeve"], "Badge"]`; `rest`
true first puts it back as it was built; `on`.
It tells where the joints are in the picture: a hand's or a foot's can be given as `at` even where a sleeve hides it. `stands` tells what a viewer reads of the
stance: the slope of `hips`, `waist` (the belt) and `shoulders` in degrees in the picture (0 level; left out where that line is seen from its end), how long
upper arm and forearm of each of the `arms` look there, in shares of the upper arm's real length (`[0.97, 0.7]`: the forearm points at the viewer and looks
short), how thigh and shin of each of the `legs` lean there (0 hangs straight down, above 0 the lower end is further right: `[35, -9]` is a knee that sticks out
sideways by 44), how straight each of the `knees` is (180), the foot it stands `on` when one leg is clearly the straighter, and `head_past`, how many pixels the
head is aside of that foot. What is posed can still be touched up as it is seen: `move`, `bend`, `outline`, `clear` and `sculpt` work where the picture shows
it, on both sides with `mirror`.

## limb
Give an arm, a leg or the trunk its form along its bones, all it wears going along, down to buttons and trims: an arm or a leg of even width looks like a hose,
and a trunk like a board. `at` `arm_l`, `arm_r`, `leg_l`, `leg_r` or a pixel on it, or `trunk`; places along it are 0 at the shoulder or hip, 1 at the elbow or
knee, 2 at the wrist or ankle;
of the trunk 0 at the hips, 1 at the waist, 2 at the neck. A trunk: `width` `[[0.55, 1.0], [0.93, 0.94], [1.36, 1.05], [1.62, 1.0]]`, `swells` FRONT `aside` 34
at 1.52 for the chest, a hollow FRONT under it at 1.2, OUT at 1.3 for the ribs.
`width` pairs `[place, share]` of how wide it is now, `[[0.9, 0.84], [1.0, 0.86], [1.2, 1.1], [1.9, 0.8]]` for an arm; past the first and the last it stays as
it is. `swells` a list of `{"at": place, "side": OUT | IN | FRONT | BACK, "by": pixels, "long": 0.3, "wide": 0.5}`, for the trunk OUT (both its sides), LEFT,
RIGHT, FRONT or BACK; `aside` 0 to 90 is how many degrees off FRONT or BACK it lies towards the outer side, on the trunk on both; `by` below 0 is a hollow,
`long` how much of the limb's half it takes, `wide` how far round it goes (0.2 a kneecap, 0.5 half of it). `mirror` "X" does the other arm or leg too; `on`
names, default all that lies close round it, clothes not yet tied to the skeleton too. It works on the form as it was built, so before or after a `pose`, but
before a `joint`. It tells
how wide the limb is now at some places, in shares of its width at 0.5; without `width` and `swells` it only tells that. A note says when a mesh is too coarse
for its new outline: `detail` it first.

## joint
Give a bent elbow or knee its bone: a skin that only follows two bones bends like a hose, round outside and pinched inside. `at` a pixel near it, or `elbow_l`,
`elbow_r`, `knee_l`, `knee_r`; `point` 0.7, how far the outer edge comes to a
corner (0 to 1; a knee 0.45); `crease` 0.8, how sharp the fold inside; `slim` 0.12, how much narrower the limb is just above the joint than below it; `on`
names, default all that lies close round the limb there: the skin, a sleeve and a long glove keep their distance.
Once, after the last `pose`: the shape is written into the mesh as it is bent now. It tells how far it is `bent`; one that is all but straight has no corner to
give.

## hang
Let what a pose has swung out hang down again: long hair, a ribbon, a tassel, which go with the bone that carries them like a board, stand in the air and fill
the gap beside an arm. `on` names, all that hang together in one step, so that a ribbon stays on the
hair; `at` the pixel from which on they fall (default the joint of that bone, for hair the nape); `keep` 0.15, how much of the swing stays, 0 plumb to 1. No
part of it gets longer or shorter. `wind` [0, 0], `[across, down]` or
`[across, down, toward you]` as shares of the weight, as in `settle`: it streams instead, its ends more than what is near the head, in waves ([0.35, 0, 0] a
fresh breeze, 0.8 a storm); the same one for the coat and the hair. After the last `pose`; then `clear` it of the shoulders. It tells how many degrees it had
`swung`.

## place
Move, turn and size things. `on` one name or several; `to` a pixel its middle goes to (or what is at `from` does), staying as far off as it was; `rest` true
stands it on what shows there instead, `tilt` true square to it; `nearer`; `metres` `[x, y, z]` to move by; `turn` degrees `about` X, Y, Z or VIEW
(above 0 is counter-clockwise as you see it); `scale` one number or `[x, y, z]`; `around` a pixel: the middle of the thing there stays put while it turns and
grows, such as an ear's
root (default its own origin); `copy` true; `name`.

## scatter
Copies of things over what shows there, also on a bridge or a ledge, unless `on` names the one thing they are to stand on. `what` names; `area` an outline or
`path` a stroke of `width`; `count` 20; `apart` metres; `size` [0.8, 1.2];
`turn` 180 at random; `tilt` 0 upright to 1 square to the ground; `sink` metres; `where` FLAT or STEEP; `on` the ground; `seed`. Near and far get as many per
square metre. The things copied stay where they are: `remove` them after, or make them out of sight.

## coat
Many copies of a small thing all over a form, as one mesh shaded as the form is: leaves on a crown, feathers, fur, scales, shingles, petals. `what` names (draw
it
large and flat with `poly` or `form`, its root down); `on` the form, all of it, or an `area` or `path` (with `width`) of it; `count` 300; `size` [0.8, 1.2];
`tilt` 0 flat on it
to 1 standing; `toward` UP, DOWN or `[dx, dy]` in the picture, else every way; `turn` degrees at random; `where` UP, FLAT (level ground only), DOWN, SIDE, LIP
or CAVITY; `apart` metres; `lift` pixels;
`colours` FORM (each takes the form's paint where it grows: paint the form first) or OWN; `vary` 0.3, how far off it takes it from; `tips` a colour each turns
to at its tip, `tipped` 0.5 how far (grass: without it, blades vanish in the ground they are coloured by); `drifts` 0 to 1 how far tall and short patches
alternate, as in a meadow (0.6); `shade` 1 lit as the form, 0 each as itself (0.7 for leaves: with 1, those that lie flat melt into one surface); `sheer` 0
metres that the sun shines into them, in LIT pictures: leaves and grass against the light then glow at their edge, and their shade is green; what is no leaf (a
figure, a stone) and the clouds throw a whole shadow on them (a tree's crown 1.5, a bush 0.5, grass 0.3); `under` the sun shines as deep into the form where
they grow on it, so that no black flecks show between them (crowns, turf); `spare` names of what has to stay in sight from here: nothing grows before it (a
window, a rune, a gate, an eye); `through`; `name`; `seed`.
LIP: rooted at the brink of a ledge and hanging over the drop beside it, held off the wall where that bulges: grass over the edge of turf, ivy, vines; `tilt` 0
straight down the wall to 1 straight out, `turn` small. The drop has to be as deep as they are long; the open edge of a sheet of ground is a brink as well.
CAVITY: rooted in cracks and joints about as wide as they are long, and at the foot of walls. What hangs from stone takes the stone's paint: give it `colours`
OWN and paint the thing itself.

## remove
Take things out of the scene. `on` one name or several.

## wind
The wind of the scene, which films show (`hand.film`, `agent_hand_film`); pictures of `look` stand still. `toward` two pixels on the ground, `[[x, y], [x, y]]`:
it blows from the first to the second; `much` 0.5, a breeze (0 still, 1 strong); `gusts` 24 metres from one gust to the next, and `speed` 7 metres that they run
in a second.
What is left out stays as it was. Gusts run over the land one after another, and grass turns lighter where one passes. Water, falls, clouds and mist move by
themselves, the last two with this wind.

## sway
What the wind does to a thing. `on` its name, several (`"Grass*"`), or a list; `kind`: GRASS (blades, reeds, flowers: each bends from its root), TREE (leans
from its foot, and close by its leaves tremble), HANGS (vines, banners: from the top), HAIR and CLOTH (on a figure that is `idle`: hung on it and worked out
with weight, wind and its body
in the way; what lies near where it is held stays), FLIES (a bird goes round in circles, beating its wings: a small mesh of a body and two wings that lie along
its own X), BLOWN (a petal, a leaf, a spark: it comes down the wind through the place it was put at, again and again), or STILL, which takes it away. `much` 1,
more or less of it than others.
Copies of one mesh each move in their own time: twenty petals and a dozen birds are enough.

## idle
A figure with a skeleton stands and waits, in films: it breathes, its weight goes slowly from hip to hip over feet that stay, its head and arms follow a little
late. `on` the figure or its skeleton; `much` 1, how far all that goes; `looks` `[[second, degrees to its left, degrees up], ...]`, where its head turns and
when, 0 0 being as it is posed;
`blinks` the seconds at which it blinks, or `"AUTO"` (it needs the shape keys eyeBlinkLeft and eyeBlinkRight, which `agent.rig.face_shapes` makes); `holds` such
as `{"Staff*": "hand_l"}`: what a hand holds, whose foot stays on the ground while the hand moves; `off` true. What is left out stays as it was. Then `sway` its
hair with HAIR and what hangs of its clothes with CLOTH.
