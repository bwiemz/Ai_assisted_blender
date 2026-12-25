# The steps of agent.hand.do

A step is `{"do": verb, ...}`. Places are pixels `[x, y]` of the view, from its top left. Lengths are pixels of the same view.
Where a step takes `on`, it is an object's name; left out, the step works on what is under its first pixel. `"Hair*"` means all whose names begin so:
paint, gradient, surface, detail, slice, band, toon, place and remove take it, or a list of names, and do each (one gradient runs over all of them). `mirror: "X"`
does a step on the other side of the object too. What `on` or `onto` names is worked on as if it stood alone: things in front do not hide it.
Colours are `"#rrggbb"` as seen on screen, or `{"at": [x, y]}`: what the thing at that pixel is painted, to match it. How far off a new form is made:
where a step takes `depth`, a name (as far as the middle of that thing, so inside it) or a pixel (as far as its surface there), and `nearer` pixels from
there; left out, as far as what shows under its own pixels, and on empty ground as far as the middle of the view.

## sculpt
A brush stroke on a thing. `path` pixels; `brush` CLAY (build up), DRAW, INFLATE, SMOOTH, FLATTEN, SCRAPE, FILL, PINCH, CREASE, GRAB (drag from
the first pixel to the last), SNAKE_HOOK, NUDGE, LAYER, MASK; `width` 60; `strength` 0.5; `pressure` one number per path pixel, 0 to 1;
`invert` true digs in; `falloff` SMOOTH, SPHERE, ROOT, SHARP, LINEAR or CONSTANT; `on`; `mirror`.

## move
Take hold of a place and pull it, what is round it following softly. `from`, `to` pixels; `width` 120, how much follows; `nearer`
pixels towards the viewer as well; `through` true takes the back along too (for whole limbs and silhouettes); `on`; `mirror`. For large soft changes: a nose,
a cheekbone or a lip is `detail` LOCAL and then `sculpt` DRAW.

## bend
Bend a limb at a joint, as an elbow or a knee: all of it past the joint swings round it. `at` the joint's pixel; `from` a pixel on the part that swings, such as the
hand; `to` the pixel that one swings toward, or `turn` degrees `about` VIEW (above 0 is counter-clockwise as you see it), X, Y or Z; `width` how softly (default: as wide as the
limb there); `with` names of what goes along: glove, cuff, sleeve; `on`; `mirror`.

## outline
Bring the edge of a thing to a line drawn beside it: the way to match a silhouette. `path` pixels where the edge should be;
`width` 120, how far in the form follows; `strength` 1; `smooth` false keeps corners; `on`; `mirror`. Says how far off the edge was and is.

## detail
A finer mesh. `how` SUBDIVIDE (`times`), REMESH (even faces of `size` pixels, joins what overlaps, keeps its paint), LOCAL (only within
`width` of the pixel `at`, faces of `size` pixels); `on` or `at`.

## draw
A form swept along a line: limbs, locks of hair, horns, ribbons, branches, cables. `path` pixels `[x, y]` or `[x, y, nearer]`;
`width` one number or several spread along it; `thick` towards the viewer, likewise (default from `section`); `section` ROUND, FLAT (a strap), LOCK
(a lock of hair, full in front and hollow behind), BLADE, RIBBON (one sheet; `curl` bends it across); `ends` ROUND, POINT, FLAT or OPEN, or two
of them; `onto` true or a name lays it on what shows there, `lift` off it: a LOCK follows the form as far as it goes and hangs down freely from
its edge, in front of what is there; `lean` turns it about its line, in degrees, one or several;
`depth` a name or a pixel to be as far off as, `nearer` pixels from there; `steps`, `sides`; `smooth` false keeps corners; `name`; `colour`; `mirror`.

## form
A solid from its outline. `outline` pixels all round; `profile` ROUND (blown up like a cushion) or FLAT (a plate, `rim` pixels of
rounding); `thick` pixels in all (default: as thick as it is wide); `back` 1 the same behind, 0 flat behind; `cell` size of its faces;
`nearer`; `depth`; `smooth` false keeps corners; `name`; `colour`; `mirror`.

## block
A solid from its outlines in two views: how to start a head, a torso, a boot, a rock. `outline` pixels all round in this view (front);
`side` pixels all round in `side_view` (the name of a view from the right or left, had with the same `at` and `across`); `square` 0 round
to 1 boxy across; `rows` 24 and `around` 24 rings and columns of faces; `smooth` false keeps corners; `name`; `colour`; `mirror`: draw one
half, from the middle round to the middle again, or a thing apart from it, such as a boot, to have two.

## revolve
A form turned on an axis: vases, columns, domes, hats, wheels. `profile` pixels down one side; `axis` two pixels (default: straight down
from the profile's innermost); `sides` 32; `deep` 0.6 squashes it front to back; `close` false leaves the ends open, for a collar, a
sleeve or a bell (default: closed, but open with `pleats`); `pleats` how many folds round it, for a skirt
or a cape, `fold` pixels deep at the far end; `smooth`; `nearer`; `depth` (default: the middle of what shows on the axis, so that it goes round it); `name`; `colour`; `mirror`.

## add
A simple solid, square to the world. `kind` BALL (even squares: good to sculpt), BOX, CYLINDER, CONE, PLANE, RING; `at` a pixel; `size` pixels,
one number, `[width, height]` or `[width, depth, height]`, or `metres` (all in the world, height upright, whichever way you look); `rest` true stands it on what shows at the pixel; `cells` how fine; `nearer`; `depth`; `name`; `colour`; `mirror`.

## poly
Faces given corner by corner. `points` pixels `[x, y]` or `[x, y, nearer]`, or metres with `space` WORLD; `faces` lists of point numbers
(default: one face of them all); `on` adds them to a mesh, welding points that meet its own; `onto` lays the points on what shows; `depth`; `smooth`; `name`; `colour`; `mirror`.

## band
A band right round a thing where you draw a line across it: belt, cuff, hem, collar, trim, hoop, bandage. It follows the form all round, back too, so never fit a ring by eye.
`path` across it from side to side, two pixels, or more for one that dips (a V in front dips behind too); `width` 14; `thick`; `section` FLAT, ROUND (a cord) or BLADE; `lift` off
it; `flare` how far the upper rim stands off, below 0 the lower one; `taut` true spans hollows as a belt does, else it goes into each fold; `on`; `name`; `colour`; `mirror`.

## cloth
A cloth that hangs: cape, coat tails, scarf's end, banner, curtain, apron. `lines` two or more paths, each running the same way across it: the edge it is held by first, then
where it passes, its hem last (`[x, y, nearer]` to billow); `folds` how many, opening toward the hem, `fold` pixels deep; `onto` the name of what it is held by (or true): it then
lies over all that shows there, `lift` 6 off it. Draw it from the side you see it best from, a cape from the back. `depth`; `nearer`; `thick` 3; `seed`; `name`; `colour`; `mirror`.

## ridge
Raise a ground mesh into hills or mountains whose top follows a line drawn in the picture. `skyline` pixels; `away` metres from the viewer, or a
pixel of the ground to be as far as; `width` pixels from foot to foot; `sharp` 0 to 1; `rough` 0 to 1; `on` the ground; `seed`.

## faces
Work on faces. Choose them with `at` pixels, `area` an outline, `path` a stroke of `width` 20, or `all` true; then `grow` rings more
(or fewer, below 0), or `like` FLAT (all that lie flat with them) or ISLAND (all joined to them); `through` takes the hidden ones too.
`op` EXTRUDE (`by` pixels out, or `to` a pixel; `times`, `scale` of the new end; `each` face by itself), INSET (`by`), SCALE (`scale`), DELETE,
COVER (a new sheet over them that ends just where `area` is drawn, `by` 4 pixels off, `name`, `colour`: a sleeve, a stocking, a bodice; then `surface` SHELL for its thickness), SEPARATE
(the chosen faces become a thing called `name`),
DISSOLVE, SUBDIVIDE (`times`), SMOOTH, FLAT, FLIP, COLOUR (`colour`); `on`; `mirror`. Each step finds its faces anew: after an EXTRUDE towards you
the same pixel is on the new end, and after one to the side maybe on another face.

## edges
Work on edges. Choose them with `path`, a line drawn along them (`near` 8 pixels; `loops` true takes their whole loops), `sharp` all that turn more than so
many degrees, or `all` true; `through` the hidden ones too; `on`. `op` BEVEL (`by` pixels, `pieces`), LOOP (a new loop across the edge under the path, `times`), CREASE (`amount`), SHARP,
SEAM, CLEAR, DISSOLVE, COLLAPSE, FILL (the hole they go round).

## slice
Cut a thing with one straight line, straight through. `path` two pixels; `keep` BOTH, LEFT or RIGHT of the line as it is drawn; `close` fills the cut; `on`.

## surface
The surface of a whole thing (`on`, or `at` a pixel). `op` SMOOTH (`angle` 40: sharper edges stay sharp), FLAT, SUBSURF (`levels` 2, live),
SHELL (`thick` pixels, live), MIRROR (`axis`, live), APPLY (what is live), RELAX (evens out lumps, `times` 5 rounds, without shrinking),
UNWRAP (`texture` 2048, the size it is laid out for), and to finish a sculpted or fused form, REDUCE (to about `faces` 5000 triangles, most where the form
bends) or QUADS (to about so many four-sided faces in even rows, for what will bend); `mirror` "X" makes both sides alike. All three keep its paint.

## merge
Put forms together. `op` JOIN (one object; pieces keep their outlines in TOON), FUSE (one skin, faces of `cell` pixels, `smooth` rounds), CUT (take the others out of it), INTERSECT; `on`; `with` names;
`keep` true leaves the others standing.

## paint
Colour on a surface, into its texture (made and unwrapped if there is none) or its vertices. One of `path` (a stroke), `area` (an outline to
fill) or `all` true; `colour`; `width` 30, or several spread along the path; `hardness` 0.7; `opacity` 1; `pressure`; `taper` true thins both ends; `softness` pixels an area's edge fades over;
`blend` MIX, MULTIPLY, SCREEN, OVERLAY, ADD, BLUR; `grain` 0 to 1 breaks it up like a dry brush (`grain_size`); `where` UP, DOWN, SIDE, CAVITY or EDGE only;
`dabs` makes a stroke of separate round dabs of many sizes, thrown that share of the width to its sides (0.2 to 0.6: clouds, leaves, moss, freckles; `seed`);
`facing` degrees, such as 60: only what is turned no further away from you, so that nothing smears round the side; `spill` true lets a stroke's width
run on over parts in front of or behind the one its line is on; `through` paints what is hidden too, straight through to the back; `into` AUTO, TEXTURE, VERTICES; `texture` 2048; `smooth` false keeps corners; `on`; `mirror`; `seed`.

## sky
A sky behind everything, to paint on. `colours` from the horizon up to overhead: one or more, or `[share, colour]` pairs (0 the horizon, 1 overhead); `strength` 1, its light
in a render; `texture` 4096. It shows in views with perspective. Then `paint` and `gradient` with `on` SKY, or whose first pixel is on the sky, paint it: clouds, a sun, stars.

## gradient
A run of colours over all of a thing, or an `area` of it. `from`, `to` pixels; `colours` two or more, or `[share, colour]` pairs; `round` true runs
outwards from `from`; and `opacity`, `blend`, `grain`, `grain_size`, `where`, `facing` (with `area`), `through` (true here, unless there is an `area`), `smooth`, `softness`, `into`, `texture`, `on`, `mirror`, `seed` as for paint.

## toon
The toon look as part of the things themselves: a material with two bands of light and a drawn outline, in the file, in a render and for a game engine. Until then, TOON is only a way
of looking. `on` one name or several (`"*"` is everything); `width` pixels of the outline (default 2 mm on a person); `line` its colour; `shadow` what shadows are tinted with; `soft` 0 to 1, the
edge between light and shadow; `rim` 0 to 1, a light rim; `off` true takes it away. You can paint on afterwards. A thing of several colours gets them in one picture: `texture` is its width, by
default as wide as those it had, or fit for its size.

## place
Move, turn and size things. `on` one name or several; `to` a pixel its middle goes to (or what is at `from` does), staying as far off as it was; `rest` true
stands it on what shows there instead, `tilt` true square to it; `nearer`; `metres` `[x, y, z]` to move by; `turn` degrees `about` X, Y, Z or VIEW
(above 0 is counter-clockwise as you see it); `scale` one number or `[x, y, z]`; `around` a pixel: the middle of the thing there stays put while it turns and grows, such as an ear's
root (default its own origin); `copy` true; `name`.

## scatter
Copies of things over the ground that shows. `what` names; `area` an outline or `path` a stroke of `width`; `count` 20; `apart` metres; `size` [0.8, 1.2];
`turn` 180 at random; `tilt` 0 upright to 1 square to the ground; `sink` metres; `where` FLAT or STEEP; `on` the ground; `seed`. Near and far get as many per square metre.

## coat
Many copies of a small thing all over a form, as one mesh shaded as the form is: leaves on a crown, feathers, fur, scales, shingles, petals. `what` names (draw it
large and flat with `poly` or `form`, its root down); `on` the form, all of it, or an `area` or `path` (with `width`) of it; `count` 300; `size` [0.8, 1.2]; `tilt` 0 flat on it
to 1 standing; `toward` UP, DOWN or `[dx, dy]` in the picture, else every way; `turn` degrees at random; `where` UP, DOWN or SIDE; `apart` metres; `lift` pixels;
`colours` FORM (each takes the form's paint where it grows: paint the form first) or OWN; `vary` 0.3, how far off it takes it from; `shade` 1 lit as the form, 0 each as
itself; `through`; `name`; `seed`.

## remove
Take things out of the scene. `on` one name or several.
