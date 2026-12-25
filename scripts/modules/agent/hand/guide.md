# Working by hand

You draw on pictures. `look` gives one whose pixels are addresses; `do` works at those pixels and shows the result from the same
place; `undo` takes a call back. What looks right comes from many small corrections, each judged with your own eyes, so:

1. Look. Say to yourself the one thing that is most wrong: first in the silhouette, then in the big forms, then in the small.
2. Read the pixels of that place off the picture, and correct it with a few steps.
3. Look at what came back. Better? Go on. Worse? `undo`, do not patch it.

Never do ten things unseen. Never add detail to a form that is still wrong. Go round: a form is right only when it is right from
the front, the side, the back and three quarters; `also: ["right", "back"]` draws those beside each picture, small, so that a mistake there shows at once.
Things face the "front" view, toward -Y; "right" sees their left cheek. Pictures after `do` are drawn as the view was last looked at: CLAY while you shape,
TOON or FLAT while you paint. Read the topics of what you are making, each with `guide(topic)`: order, character, face, hair, creature, clothes, props, landscape,
painting, finishing, judging. Name things so that one name with a star means a group (`Hair1`, `Hair2`: `"Hair*"`), and hide what is in the way with `without: ["Hair*"]`.

## order
- Reference first: give `look` a drawing or photo as `reference` ("OVER" to trace, "OUTLINE" to compare). It measures where the outlines
  part. Without one, decide in words before you start: height, heads tall, three colours, one motif, what is large, middle and small.
- Block in with few simple forms at the right size and place, clay only: `block` for a head, a body, a shoe or a car, whose front and side
  outlines you can both draw (it is right from two sides at once, with clean rings of faces); `draw` for limbs, `revolve` for round things,
  `form` for a mass seen from one side, `add` for boxes and planes. Get the silhouette right from two sides before anything else.
- Join and shape: `merge` FUSE what is one skin, `outline` its edges to the drawing, `move` large parts, then `sculpt`.
  Where strokes left lumps, `surface` RELAX evens the faces out without flattening the form.
- Look closer with `box` for each part, and work there: a face or a hand needs a view of its own, 600 pixels or more across it.
- Detail last: `faces`, `edges`, thin forms on top (`onto`), then paint.
- Work on copies of the same thing once: `mirror: "X"` for a body, a face, armour. Break the symmetry at the end, with hair, a strap, a pose.

## character
- Heads tall: about 7 to 7.5 for an adult hero, 6 to 6.5 for a youth, 4.5 to 5 for a child. Legs are long: the crotch is at or
  above the middle. Small hands and feet for a youth; a neck thinner than a real one; a waist well in from ribs and hips.
- The figure reads in curves that never face each other: where one side bulges, the other is flatter or bulges elsewhere.
- From the side it is an S: chest forward, belly back, thighs forward, calves back.
- Pose it before you dress it: weight on one leg, the hips tipped down to the free side and the shoulders the other way, the free knee `bend` a little and that foot set out
  and forward, elbows never straight, wrists and fingers curved. Straight parallel legs and level shoulders look like a doll.
- Shoulders are not balls stuck on: start the arm well inside the chest, FUSE it with the torso, or cover the joint with a sleeve or a pauldron.
- Body under clothes: model it only where it shows. Leave a gap of 5 to 10 mm between skin and cloth, or it shines through.

## face
- An egg, narrow at the chin, with the eye line at or just under the middle of the head. Eyes are wide, about a fifth of the
  head's width each, one eye's width or a little more apart. Nose and mouth are small and low; the nose is a point, not a bridge.
- From the side: brow, a dip at the eyes, the nose's point, lips behind it, a clear chin. The cheek runs flat from eye to chin at
  three quarters; that line makes or breaks an anime face, so check it from `az30` and `az45` more often than from the front.
- Start from one `block` of the whole skull and jaw, sockets as wide shallow dents. Paint eyes, brows and blush on one side with
  `mirror: "X"`; an upper lash is one stroke whose `width` list swells in the middle ([3, 11, 14, 10, 2]).
- Keep it smooth: large SMOOTH strokes, no lumps under the light from the side (`light`). Eyes, brows and mouth are painted or thin
  forms laid on, not carved.

## hair
- A cap a little larger than the skull, then locks on it, in this order: back, sides, fringe, then a few loose ones. `draw` them `onto` the cap: from its edge on they hang by
  themselves. Draw back and sides from the "top" view or `az180el40`, the fringe from `az0el40`, where whorl and tips both show; look at each from the side.
- A lock is `draw` with section LOCK, wide in its upper third and pointed (`width` [30, 44, 26, 3]), its path an S or C and never
  straight. Start it from the whorl or the parting. Neighbours overlap by a third.
- Three sizes: a few large locks make the shape, middle ones break its edge, thin ones fall across. About 60 : 30 : 10. No two next to
  each other alike in length, width or curve: a row of equal spikes is the commonest mistake.
- The outline of the hair is what one sees. Look at it as SILHOUETTE.
- Colour: one `gradient` over `"Hair*"`, dark at the roots to light at the tips. The sheen is one bright band round the head a third of the way down, broken at each lock: on each lock a short
  upright wedge or two, wide at the top and pointed below, not a curved dash, which looks like an eyebrow. Then a darker line or two down the large locks (`width` [0, 4, 0]).

## creature
- Decide the pose first and draw its one long curve: from the nose over the back to the tail's tip. Then proportions: for a cute one the head is as large as the
  body, the eyes low and far apart, the muzzle short, legs short; for a noble one a small head, a deep chest, a drawn-in belly, long legs.
- `block` head and body, half an outline each with `mirror: "X"`. Muzzle: `draw` toward you (`path` with a third number, `width` and `thick` falling), a third of
  the head wide. Neck, haunches (a flat BALL lying on the side), legs (`draw`, thicker at shoulder and hip, thin above the paw) and paws (a BALL longer than wide).
  Ears: `form` of one ear, set a little back, its root well inside the skull; turn it with `place` `around` its root.
- Tail, cheeks and chest fur are few large tongues, not hairs: `draw` with section ROUND, full in the middle and ending in a POINT, three to five that overlap and
  fan out. FUSE each group (head with muzzle, cheeks and ears; body with neck and legs; the tail) with `cell` 4 and `smooth` 4, then RELAX, then `outline`
  against the drawing from the front and the side. Keep head, body and tail apart until the end: easier to pose, paint and unwrap.
- Check from the side before you paint: legs under the weight, a neck that comes out of the back and not the chest, a belly line that rises to the hip. Toes are two or
  three short CREASE strokes; eyes, brows and nose as in `face`.
- Coat: one colour, a lighter one underneath (muzzle, chest, belly, tail's tip), a darker one at the ends (ears, paws). Where two meet, a row of pointed teeth along the
  fur, long and short, never a straight line or a blur. A few long strokes a little lighter and darker than the coat, `width` [2, 9, 2], that follow the form.

## clothes
- Large quiet areas against small busy ones: detail belongs at collar, cuffs, belt, hem and one shoulder. Leave the rest plain.
- What lies close (bodice, sleeves, gloves, stockings) is `faces` COVER: an `area` over the limb with `through`, lifted 3 to 6 mm. What
  hangs is `cloth` with `folds` (cape, coat tails, sash) or `revolve` with `pleats` (skirt), its folds modelled, not painted on.
- What goes round (belt, cuffs, hems, collar, choker, garter) is a `band`: one line across the thing. Every hem and cuff gets one, in the accent colour, thin.
- Every edge has thickness: `surface` SHELL, or a `band` or a trim drawn along it (section FLAT, `onto`). Trims, buckles and seams make it look made.
- Cloth falls from where it is held (shoulder, elbow, belt): few folds, long and tapering, each a pair of a sharp ridge and a soft valley.
- Repeat one motif in three sizes. Put one thing on one side only.

## props
- Overstate: thicker, more tapered, more curved than the real thing. Then bevel every edge (`edges` BEVEL with `sharp`), wide on large
  pieces; no edge in such a game is a knife's.
- Large, middle, small, as with hair. Rock and stone are flat facets with crisp edges and rounded corners, not noise: cut a
  coarse BALL (`cells` 3) with ten or so `slice` from five sides, `surface` FLAT, BEVEL the sharp edges, then paint it dark, the faces that look UP light,
  and moss in `dabs` on top. No two rocks of a group from the same side.
- Nothing floats and nothing only touches: push things a little into what they stand on.

## landscape
- Compose from a standing eye (`stand`, `toward`, 1.7 m up, lens 24 to 35), as a painter would, and work in that view; check from the top.
- Three depths that differ in value: near and dark with crisp detail, the middle ground lit, where the eye goes, the far one pale and bluish with
  hardly any detail. Then one landmark, off the middle, against the brightest part of the sky, and a path or river that leads to it.
- The sky is a third of the picture: `sky` early, pale and warm at the horizon and deep overhead. A cloud is three layers of `paint` with `dabs`, the
  same path each time: a blue-grey one, a pale one a little up toward the sun, a white one smaller and further up; its foot flat, its top in big and
  small bulges. One large heap, two or three small ones, much of the sky clear, and a few thin streaks (`width` [2, 20, 2], `hardness` 0, `grain`).
- Ground first (`ridge` far, middle and near, each with its own skyline: long slopes, one main peak, lower ones beside it, never even
  waves), then cliffs (`draw`, `form`, `slice`), then trees and rocks (`scatter` in uneven groups: a big one, two middle, several small;
  leave clear ground between groups), then paths, then paint (`paint` with `where` UP for grass and snow, SIDE for rock).
- Far mountains are painted, not sculpted: SMOOTH their lumps away, then a `gradient` from pale blue-green at the foot to violet-blue on top; on each
  flank away from the sun one large `area` of a darker blue with a toothed edge along the ridge; five to ten narrow ribs that run down and end in a point,
  dark on one side and a few pale on the other; snow as an `area` whose lower edge hangs in long teeth, white in the sun and pale violet in the shade. All
  with `smooth` false: curves melt a mountain. Last a pale haze at the foot, `opacity` 0.6 with a wide `softness`.
- One picture over a whole valley is blurred at your feet. Where one stands or walks, lay a piece of its own: `faces` COVER with the path or clearing as
  `area` and `by` 0.6, then paint that: two darker wheel tracks, a light middle, a few `dabs` for stones, a ragged green edge, and small rocks along it.
- Trees are a few clear balls of leaf on a visible trunk, dark below and light on top, not a cloud of noise. Join five to eight balls of three sizes, `gradient`
  over all of them at once from dark blue-green at the bottom to yellow-green on top, draw one spray of five to seven leaves with `poly`, and `coat` the crown
  with 500 to 900 of it. Then JOIN crown, leaves and trunk. Make two or three kinds, and shrubs: one tree repeated shows at once.
- No bare flat ground: a low rise in the foreground, a change of colour every few metres, and the edge between path and grass broken by tufts.

## painting
- Flat colours first, for the whole thing, and judge them together (`look` mode FLAT). Few hues: one leads, one supports, one small accent.
  Skin and light colours warm; shadows shift to violet or blue, never to grey.
- Then a `gradient` over each part, a tenth to a fifth lighter where it should be seen (face, chest) and darker and cooler at its ends (feet, hair roots, hem).
- Then form: `paint` MULTIPLY with `where` CAVITY in a cool mid tone, `where` EDGE with SCREEN in a light warm one, both under 0.4 `opacity`.
- Then lines and patterns by hand: seams, folds, a hair sheen as a broken band. Hard edges (`hardness` 1) for shapes, soft ones for blush.
- Paint each side from a view that faces it. What you see at a slant smears when seen from elsewhere: `facing: 60` keeps a stroke or an area to what is turned to
  you, and the next view, 60 degrees on, does the rest; take the same colours with `{"at": [x, y]}`. A band right round a form: the same height painted from
  front, right, back and left, or `through` true from the front where front and back are alike.
- `grain` 0.2 to 0.4 on stone, wood and ground takes the plastic look off. None on skin and metal.

## finishing
- TOON is only a way of looking: the file has plain materials until the step `toon` gives everything (`"*"`) its bands of light and its outline. Do it last, and render to see it.
- Fewer things: JOIN all locks to one, a garment with its trims to one, left and right to one. A character is five to ten things, not sixty.
- A fused or sculpted form has far more faces than a game wants. When its shape is right, `surface` QUADS for what bends (a head 3,000 to 6,000 faces, a body 6,000 to
  12,000, a tail 1,500) and REDUCE for what does not (a rock 200 to 800, a lantern 1,500 to 3,000); the paint stays. Look again: thin tips and creases suffer first.
- Paint fine things after that, not before: a new mesh takes the old paint from a picture of the same size, and each time a little sharpness goes.

## judging
- Shrink it: `look` at `size` 192. Can you tell what it is, and where to look first?
- SILHOUETTE from four sides: interesting and readable without the inside?
- CLAY with `light` from the side: lumps, dents, faceting?
- FLAT: do light, middle and dark make three clear groups?
- Then `agent.health.report`, `agent_render` with real light, and `agent.contact` for things that float. Say plainly what is still not right.
