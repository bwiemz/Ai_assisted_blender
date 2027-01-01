# Working by hand

You draw on pictures. `look` gives one whose pixels are addresses; `do` works at those pixels and shows the result from the same
place, on this scale: LIT is how it will look in a game, CLAY its form alone; `undo` takes a call back. What looks right comes from many small corrections, each
judged with your own eyes, so:

1. Look. Say to yourself the one thing that is most wrong: first in the silhouette, then in the big forms, then in the small.
2. Read the pixels of that place off the picture, and correct it with a few steps.
3. Look at what came back. Better? Go on. Worse? `undo`, do not patch it.

Never do ten things unseen. Never add detail to a form that is still wrong. Go round: a form is right only when it is right from
the front, the side, the back and three quarters; `also: ["right", "back"]` draws those beside each picture, small, so that a mistake there shows at once.
Things face the "front" view, toward -Y; "right" sees their left cheek. Pictures after `do` are drawn as the view was last looked at: CLAY while you shape,
TOON or FLAT while you paint, LIT once there is a `light`. Read the topics of what you are making, each with `guide(topic)`: order, character, face, hair,
creature, clothes, props, portrait, valley, landscape,
painting, finishing, film, judging. For a person begin with `guide("portrait")`, for a landscape with `guide("valley")`: each a finished picture as steps to run
as they stand, and then to change. Name things
so that one name with a star means a group (`Hair1`, `Hair2`: `"Hair*"`), and hide what is in the way with `without: ["Hair*"]`.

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
- A person who may be a young woman in a costume begins with the step `figure`: finished, in your colours, in one step; `guide("portrait")` is a whole picture
  of her. What follows is for one who is drawn from the start, and for all that you change on her.
- Heads tall: about 7 to 7.5 for an adult hero, 6 to 6.5 for a youth, 4.5 to 5 for a child. Legs are long: the crotch is at or
  above the middle. Small hands and feet for a youth; a neck thinner than a real one; a waist well in from ribs and hips.
- The figure reads in curves that never face each other: where one side bulges, the other is flatter or bulges elsewhere.
- From the side it is an S: chest forward, belly back, thighs forward, calves back.
- To start a hero, do not build a body from balls: `agent_create` (or `agent.hero`) gives a well made one with a skeleton and a face to work on; then everything
  that makes it
  someone is by hand, in this order: clothes close to the skin, what hangs, trims, the face, hair, small things, `finish`, `light`, `pose`.
- A figure with a skeleton is dressed as it stands and posed last with `pose`: a `stance`, then one or two pulls with `at` and `to`, then `hands`. What takes
  the
  stiffness out of STAND or POISE: the hips a hand's breadth further over the standing foot, both feet put back where they were (`at` and `to` the same), the
  free knee `toward` the other and the viewer, the chest and the head each `tilt` 4 to 6 to that side.
  Shares that worked: `turn` the pelvis `tilt` -4, spine_01 3, spine_03 7, the head -9; the hips 8 pixels over the standing foot and 6 up in a picture 1.8 m
  across, until that leg is straight. A foot's `flex` lowers its toes, `abduct` swings them out, `twist`
  only rolls it; heel up, the ball bends back as far as the foot goes down. Then look from the "right" whether both soles are on one line.
  Livelier, the S: push the pelvis out past the standing foot (5 centimetres beyond the ankle on a figure of 1.6 m) and tip it 14 degrees; bring the ribs back
  the other way (`turn` spine_01 `tilt` 14, spine_03 -24), so that in the picture hips and shoulders slope some 10 degrees each, against one another, and the
  head `tilt` -6.
  Then look in the picture, not at the bones: the belt and the pit of the neck both stand over the standing foot, within 2 centimetres. A pelvis tipped by 20
  degrees threw the belt 7 centimetres to the free side while its bone was over the foot, and everyone who saw it said that neither leg carries her; with the
  neck 8 centimetres past the foot on the outer side she tips over. With the pelvis left between the feet the figure leans like a plank.
  Turn the chest to the viewer (spine_03 `twist`), or its far shoulder is lost and its near side is one bare wall. The standing leg is all but straight (175
  degrees), its foot turned about 30 degrees off the line to the viewer: at 16 a high heel seen from the toe looked perched on tiptoe, and with both feet turned
  far out it is a duck's stance.
  The free foot is drawn in beside it, under the middle of the body, on its ball (`flex` -38, the ball 38), and its knee, bent by 50 degrees, goes out and
  forward (`toward` a point 0.3 m aside of it and 0.35 m to the viewer): so the thigh slants one way and the shin the other. Two legs that slant alike look like
  a slide, and a free foot set out
  flat does just that, however the knee is bent. With the knee turned to the viewer instead, only 0.1 m aside, people no longer saw which leg carries her. The
  price of a knee so far out is high: all fourteen who compared that figure with another named this leg its worst fault, the knee bulging sideways and the shin
  set off beneath it in a wide boot top, as if out of joint. `pose` tells such a knee in `stands`, under `legs`: `[35, -9]` there.
  Drawn in to `[24, -2]`, with the foot moved back behind the knee, nobody called the leg broken any more, but all six who saw it named the foot instead: a
  short shin, the heel hidden, a toe that dangles; and all six liked the old outline better, for the gap between the legs and the heel in sight. Both at once,
  `[28, 10]`, the foot beside the standing leg, heel in sight and toe on the ground, did no better: four of four named that leg the worst fault again, now as
  one straight slant with no bend to be seen at the knee, so that nothing seemed to lift the heel. A knee that is bent must look bent.
  A studio's own figure, measured in four poses, bends that knee by 40 to 48 degrees, its thigh upright in the picture or slanting in, its shin 8 to 19 off the
  plumb line. Built so here, `[0, 18]`, the leg lost by 2 to 6 against the old one: bent towards the viewer it only looks short, its heel hides, and two dark
  stockings run into one shape. What people read is the outline: a gap between the legs, a corner at the knee, a heel beside the foot. Keep those, and look at
  the picture before you trust a number.
  The top of a stiff boot gapes round a bent leg, a bucket that 14 of 16 named: `limb` with `on` the boot takes it in, `swells` at 1.27 IN by 5 millimetres and
  BACK by 8, both below 0; at twice that the stocking comes through. Behind such a knee the calf stands out over the rim as a shelf: on all the leg wears, BACK
  18 millimetres in at 1.17 (`long` 0.34, `wide` 0.6) and 22 out at 0.86. At 30 in and 16 out the leg was pinched under a lumpy knee, and all eight who saw it
  said so.
  `pose` tells how the figure `stands`: `hips` and `shoulders` should slope against one another, and people read the belt, the `waist`, as the hips.
  A foot that points at the viewer is a stub: turn its toes off that line, by 25 degrees or more, and the knee with them: a foot turned by 50 on its own, away
  from the shin and its lacing, looked like a twisted ankle. Foot and knee stay within 15 to 20 degrees of one another.
  In a quiet stance, hips hardly tipped, the free foot stands a little out from under its own hip (33 pixels aside of it there, `nearer` -20, its toes `flex`
  -41 and the ball 41) and its knee comes 70 pixels `toward` the standing leg and to the viewer; knees that touch look knock-kneed. In the S that knee goes out
  instead, as above. Show the figure on some ground: without a shadow under its soles any figure hangs in the air, and one that shows past the toe lifts it
  again: paint it as long and as wide as what touches the ground, along the foot. A bent forearm lies in the picture, elbow, wrist and hand side by side: one
  that points at the viewer covers its own elbow and looks like a stump. A hand that offers something reads best open and
  low before the hip, `palm` up; a staff stands on the ground beside
  the feet, a hand's breadth further out than the hip, and is held with `holds` at the height of the ribs, the elbow `toward` a place below and behind: so the
  arm bends by a third to a half, and not like a hose. Any other
  is posed before it is dressed: weight on one leg, the hips tipped down to the free side and the shoulders the other way, the free knee `bend` a little and
  that foot set out
  and forward, elbows never straight, wrists and fingers curved. Straight parallel legs and level shoulders look like a doll, and so does a head that tilts
  alone: hips 14 degrees one way, waist and chest 9 and 11 the other, the head only 6.
- Hands carry the pose. Say where they look, not how they turn: `at` the wrist, `to` where it goes, `toward` for the elbow, `fingers` and `palm`, then `hands`.
  A hand on the hip has its `fingers`
  forward past the belly and its `palm` on the body, the wrist a palm's depth `nearer` than the hip, and is looked at from the side too, or its fingers sink in.
  Locks in front frame what is worn on the chest and leave it free.
- An arm or a leg of even width is a hose, whatever is painted on it. Give it its form with `limb`, before the `pose`: an arm `width` `[[0.76, 0.95], [0.9,
  0.85], [1.0, 0.89], [1.1, 1.06], [1.22, 1.17], [1.4, 1.08], [1.76, 0.87], [1.9, 0.86]]`, narrow above the elbow, fullest a palm's breadth below it, and no
  thinner than that at
  the wrist, or it looks pinched into the glove; with `swells` 4 mm BACK at 1.0 (`long` 0.12, `wide` 0.26: the bone), 3 mm in just above it, 7 mm FRONT at 1.2
  (the forearm's muscle).
  Judges find no muscle in such a forearm, but do not answer that with more: a further 1.18 at 1.26 and 10 mm FRONT on top of it, with 0.82 at the wrist, was a
  forearm that balloons and then pinches to all six who saw it.
- `pose` tells in `stands` how long the `arms` look. An upper arm at 0.96 beside a forearm at 0.83, its elbow below the belt, was too long for three of eight;
  with the elbow further back, 0.87 beside 0.86 and level with the belt, nobody said so.
- Then a bent elbow or knee needs its corner: after the last `pose` a `joint` on each that is bent by more than a third, `point` 0.7 to 1.0 for an elbow, 0.45
  for a knee. Low in that range some still called the elbow a hose, at 1.0 some called it a boxy corner: the point alone does not make an elbow, so spend no
  more than a try or two on it. Then a pale crease or two that start broad at the inside of the bend.
  What is still off is `reshape`, the inner edge given as `stay`. On bare skin a soft red (opacity 0.35) on the point and none of the hair's shadows.
- A forearm that is three quarters of the upper arm looks stubby once a cuff covers its end: with gloves or wide cuffs make its bone 0.95 as long, before the
  sleeve is drawn, and let the cuff begin only at three quarters of it. The sleeve runs on under the cuff: where glove and sleeve meet in the open there is a
  step.
- An arm lifted to the height of the shoulder takes the shoulder along: `turn` its clavicle by 12 degrees or more too, or the sleeve stays low and the side of
  the bodice stretches to it like a web; at 12 people still found the shoulders too level, at 34 with the chest tipped after it all four who saw it called the
  shoulder hiked: the sleeve sat in the hair and the neck was short.
- Two arms that make the same bend at the same height read as a W, however well each is made. Give them different work: one folded, its forearm upright and the
  elbow at the waist (100 to 110 degrees), the other reaching, its elbow in the open and nearly a head higher (125 to 150). Daylight between each elbow and the
  body: an upper arm on the ribs is a sliver, and its shoulder drowns in the chest.
- Once the head and the chest lean, long hair stands off like a board: `hang` it, with the ribbons on it, in one step. That alone gives back the gap between the
  arm and the body. No lock over the shoulder of a raised arm, nor over the upper arm of the other: where hair hid that one, its forearm seemed to grow out of
  the waist. Draw one that is too long anew, as squashing it turns its waves into kinks.
- A trunk with folds painted on it is still a flat board to those who look. Its form comes first: `detail` SUBDIVIDE on what it wears (that keeps shape keys),
  then `limb` at `trunk`, all before the `pose`; after it the flank under a raised arm with one `reshape` along one clean line, as several `move`s leave it
  lumpy; folds last, as the figure stands, and not the same on both sides.
  Do not expect much of it: eight versions of one figure's trunk and stance were marked no higher than the first. When two tries at a part have not helped, turn
  to the part people name first.
- A hand for gloves is slim: the palm as long as the middle finger, fingers that taper to a soft point, and a thumb that reaches the middle of the index
  finger's first bone, or it cannot close over a hilt. What it holds is as thick as two of its fingers, no more.
- A hand that holds a staff with its palm to the viewer shows one flat block between the wrist and the fingers. Paint one thin crescent of shade on it, from the
  web of the thumb round its mound and down towards the wrist: then it has a thumb.
- Shoulders are not balls stuck on: start the arm well inside the chest, FUSE it with the torso, or cover the joint with a sleeve or a pauldron.
- An arm is no pipe: it swells below the shoulder and again below the elbow, is narrow just above the elbow and at the wrist, and its two sides swell at
  different heights. A leg likewise: the calf's outer side is fullest higher
  than its inner one: `limb` with `swells` OUT 6 mm at 1.25 and IN 5 mm at 1.35 does it.
- Legs that read as pipes get their form from `reshape`: from the front the outer and the inner edge of the whole leg, from the "right" its front and back. In
  shares of the thigh's greatest width, which is in its upper third: just above
  the knee 0.6, below the knee 0.55, the calf 0.68, the ankle 0.32. A boot's shaft and cuff follow the calf at 5 millimetres, or it is a bucket.
- A boot is a foot first: a `block` from the side and the top with the heel raised, an arch and a toe that ends in a soft point; a waisted sole under it, a heel
  of its own; the shaft a second `block`, FUSED with it. Look at it
  from the side: one must see daylight under the arch. A toe cap in the colour of the sole makes it a shoe, one of gold a toy. Then `faces` DELETE the bare foot
  in it, once the body is bound, or it shines through.
- Body under clothes: model it only where it shows. Leave a gap of 5 to 10 mm between skin and cloth, or it shines through.

## face
- An egg, narrow at the chin, with the eye line at or just under the middle of the head. Eyes are wide, about a fifth of the
  head's width each, one eye's width or a little more apart. Nose and mouth are small and low; the nose is a point, not a bridge.
- Measured on heads of a current studio game, turned to three quarters, in shares of the head's height from the crown of the hair to the chin: the middle of the
  eyes 0.64 down, the mouth 0.87, one iris 0.11 wide and 0.12 high, the hair 0.94
  wide with all its locks. Eyes made by feeling come out too wide (0.17), too low (0.69) and round; with them the hair was 1.22 wide, and the whole face looked
  like a doll's. Measure yours so before you change a single line of it.
- From the side: brow, a dip at the eyes, the nose's point, lips behind it, a clear chin. The cheek runs flat from eye to chin at
  three quarters; that line makes or breaks an anime face, so check it from `az30` and `az45` more often than from the front.
- Start from one `block` of the whole skull and jaw, sockets as wide shallow dents. Paint eyes, brows and blush on one side with
  `mirror: "X"`; an upper lash is one stroke whose `width` list swells in the middle ([3, 11, 14, 10, 2]).
- To give a face other forms, `reshape` it with all lines of a view at once, in this order: from the front the jaw from ear to chin, both lids and the mouth,
  with the eyes in `with`; from the "right" the profile
  (forehead, the dip between the eyes, the nose's point, the lip, the chin, the way back under it); from `az-40` the cheek: in at the eye, out below it, by a
  few pixels. Judge it bare, in CLAY, from three sides, before anything is painted.
- One line alone is changed with `move`: a path for `from` (the upper lid as it is) and one for `to` (as it should be), `width` about the height of the
  eye. Calm: the upper lid flatter, its outer end lower, the lower lid up a little. Then a few strokes and no more: a dark lash line of its own (`draw`, `onto`,
  thickest at two
  thirds, a short flick at the end), brows thin and a little inward, `paint` blush low on the cheeks with `hardness` 0 at 0.3 `opacity`, a short line for the
  nose, a warm darker one for the mouth.
- The iris is large: the upper lid cuts it and the lower one touches it; a whole ring of white round it stares, and so does a pupil wider than a third of it.
  Large irises look cross-eyed when both point straight ahead: turn each a little outward. Lower the lash's inner end, lift the outer one. Then the jaw in one
  `move`: from the
  ear a soft line in to a small chin, no corner where cheek and jaw meet. Judge a face as small as it will be seen, with the whole figure in the picture, and
  not only close by.
- An ear that hair covers breaks the line of the cheek from the other side. From the "right", `move` it into the head: `from` and `to` the same line down the
  ear, `nearer` minus its own depth. From the front, with
  `through`, the cheek beside it is drawn in as well, and the jaw looks heavy.
- Lashes: put the middle of the stroke on the skin just outside the opening, and let its `width` cover the lid's edge; a line over the opening itself sinks
  behind the eyeball. Three pieces: the long arc, thickest at its outer third, and
  two short flicks at the outer corner; then a fine lower line on the outer half alone, and a thin fold above in a deeper skin tone. The shade of the lid on the
  eye, blue and `blend` MULTIPLY over the upper third, sets the eye into the face.
- An eye is a story in five tones: near black at the top, the full colour in the middle, a light neighbour of it at the foot (blue to mint); a dark ring, a dark
  pupil, one large light up on the side the light comes from and a small one across from it.
- A smile that is painted beats one that is cut: close the slit with `reshape` (both lips on one line) and `paint` the mouth on the smooth skin: a deep red
  shape, a light strip for the teeth under its upper line, a pink tongue at its foot. A slit that is only pressed shut shows as a dark line once the head tilts:
  delete the faces inside the mouth and merge each point of the lower lip with the one above it.
- After the last `reshape`, `finish` the face as SKIN: that draws its shadow map anew. The old one shows the old mouth and jaw as smears.
- A face seen from a little below, or with the light from above, is all in the light: a hard shade over a cheek or forehead ages it. `finish` SKIN with
  `cast_on` 0 and `corners` 0 keeps it clean; the neck under the chin has the one shade, a warm rose.
- The corners of the mouth decide the mood: a little up, the lips a finger's breadth apart with a warm dark between them, is a smile at any size; a short flat
  line is a doll.
- Keep it smooth: large SMOOTH strokes, no lumps under the light from the side (`light`). Eyes, brows and mouth are painted or thin
  forms laid on, not carved.

## hair
- A cap first: `faces` COVER over the skull with `through`, 4 pixels off it and in the hair's colour. Everything else lies over it, `onto` it, and starts at the
  whorl or the parting:
  a layer that starts lower than the crown looks like a lid.
- Good hair is about a dozen great locks, not fifty ropes. Each is one sheet a quarter to a third of the head wide that parts only near its end: `draw` LOCK
  with `tips` 2 or 3 and
  `part` 0.55 to 0.7. All of it is shaded as one round form, with fine strands painted along each lock by `finish`; ropes side by side, each with a light and a
  dark side of its own, look like noodles.
- In this order: an under-layer over the nape a tone darker than the rest, five to seven `tips`, so that one looks into depth and not at the neck; the back in
  three such locks, the middle one
  longest and over the other two; each side one, over the ear; each temple one, from the parting past the cheek to the collar: what goes on down to the chest
  hides the shoulders and all that is worn there, so let one thin lock do it, on one side only; the fringe three or four; then six or eight thin ones of one tip
  over the seams between them.
- Draw each where it is seen from outside: the back from `az180el8`, a side from `az78el8`, a temple from `az40`, the fringe from the front. A lock with a
  `depth` goes just where its path does, each point as much `nearer`
  as its third number says: so it leaves the head in a curve of its own, out over the ear, in at the neck, out again at its end, and not as a cloth that clings.
- Widths as [0.3, 0.85, 1, 1, 0.95, 0.95, 1, 0.95, 0.8, 0.6, 0.4] of the widest for a sheet with tips (it stays wide; the tips do the narrowing), [0.1, 0.7, 1,
  1, 0.9, 0.6, 0] for one of a single tip; `thick` about a third.
  A path is an S, at the end a C; never straight, and never so that a point lies above the one before it.
- Tips make the fringe: never level nor all alike. The middle one longest, down between the eyes; those beside it to the brows; the outer ones along the cheeks.
  No eye is covered, no ear bare from the side.
- The temple, in front of the ear, is where skin or the cap's edge shows. A lock down past the jaw covers it and frames the face.
- The outline of the hair is what one sees. Look at it as SILHOUETTE: sides that fall like a wall look like a helmet, so on each let one or two thin locks leave
  it and turn out, and one small one stand up at the crown.
- Large, middle and small about 60 : 30 : 10. A row of equal spikes is the commonest mistake, single threads the next.
- Fringe locks are claws: five to seven, their roots close together at the whorl, wide at the forehead, ends curved all to one side, with gaps in which forehead
  and brows show; a thin one in each of the wider gaps. If they touch all along
  they are a curtain, and no line you paint on them brings the gaps back.
- One small thing worked finely tells the scale of all the rest: a braid (`section` BRAID) from the temple round to a bow at the back, laid on the outside of
  the locks, its beginning under one of them.
- Then JOIN the locks of each layer, one `gradient` over `"Hair*"` with a second hue toward the tips, and `finish` HAIR, which gives it its strands, its line
  and its ring of light.
- The light on hair is one band with teeth, a third of the way down from the crown (`ring` about 0.4), and all the rest is calm: few lines, wide apart. A pale
  colour takes it best; a deep one makes the strands louder than the form.
- What frames the face are two locks of one tip that curl in over the cheeks and end at the height of the mouth, broad at the eye. With them the face is a
  narrow oval, however round the head; straight strips beside it make it square.
- Quicker, for short hair or someone far off: `hair` makes a whole layer from its tips. The back eight to twelve, each side two or three, the fringe five to
  nine, with a name of its own each; look at the back from `az180el35`, the fringe from
  `az0el35`, a side from `az75el20`, where whorl and tips both show. `part` 0.55 to 0.7 for a fringe, 0.7 to 0.8 for the middle of the back. At the sides its
  tips lie closer together, each a little higher than the last,
  `part` 0.5: two far apart there make one broad leaf that hangs beside the figure.
- After the pose: hair hangs. Where the head leans, `bend` each large lock back by the same angle, so that it falls straight down. Back hair and
  sides go behind the shoulders again with `move`, from the "right"; then `clear` the locks in front `of` the sleeves and the jacket (not the back hair: what is
  in a shoulder would come out in front of it), and a
  skirt or coat of the thighs. A lock that cuts through a sleeve looks like a torn sleeve.
- Long hair hangs behind the arms: from the "right", `move` what reaches the shoulders back by a hand's breadth, or it cuts through them when the figure is
  posed.

## creature
- Decide the pose first and draw its one long curve: from the nose over the back to the tail's tip. Then proportions: for a cute one the head is as large as the
  body, the eyes low and far apart, the muzzle short, legs short; for a noble one a small head, a deep chest, a drawn-in belly, long legs.
- `block` head and body, half an outline each with `mirror: "X"`. Muzzle: `draw` toward you (`path` with a third number, `width` and `thick` falling), a third
  of
  the head wide. Neck, haunches (a flat BALL lying on the side), legs (`draw`, thicker at shoulder and hip, thin above the paw) and paws (a BALL longer than
  wide).
  Ears: `form` of one ear, set a little back, its root well inside the skull; turn it with `place` `around` its root.
- Tail, cheeks and chest fur are few large tongues, not hairs: `draw` with section ROUND, full in the middle and ending in a POINT, three to five that overlap
  and
  fan out. FUSE each group (head with muzzle, cheeks and ears; body with neck and legs; the tail) with `cell` 4 and `smooth` 4, then RELAX, then `outline`
  against the drawing from the front and the side. Keep head, body and tail apart until the end: easier to pose, paint and unwrap.
- Check from the side before you paint: legs under the weight, a neck that comes out of the back and not the chest, a belly line that rises to the hip. Toes are
  two or
  three short CREASE strokes; eyes, brows and nose as in `face`.
- Coat: one colour, a lighter one underneath (muzzle, chest, belly, tail's tip), a darker one at the ends (ears, paws). Where two meet, a row of pointed teeth
  along the
  fur, long and short, never a straight line or a blur. A few long strokes a little lighter and darker than the coat, `width` [2, 9, 2], that follow the form.

## clothes
- Large quiet areas against small busy ones: detail belongs at collar, cuffs, belt, hem and one shoulder. Leave the rest plain.
- What lies close (bodice, sleeves, gloves, stockings) is `faces` COVER: an `area` over the limb with `through`, lifted 3 to 6 mm. What
  hangs is `cloth` with `folds` (cape, coat tails, sash) or `revolve` with `pleats` (skirt), its folds modelled, not painted on.
- First the body under them: a waist, a ribcage, a chest seen from the front and the side. Cloth drawn over a tube stays a tube, whatever is painted on it.
- A coat or a jacket is one sheet right round (COVER with `through`, `taut` 1), its front left `open` in one curve from the neck to the belt: in two halves it
  gapes at the side. Lapels are a second COVER on it with a notch and a peak,
  a seam runs from the armpit past the chest to the belt, and two folds start where it is pulled: at the armpit, above the belt.
- Its skirts are a `revolve` seen from the "right" on an axis that leans back, with some 20 uneven `pleats` (`vary` 0.5, `fold` as deep as a twentieth of its
  length or more: they must show in the hem and the outline, or it is a lampshade with stripes) and a wide flare; then COVER it `by` 0 with an `area` that
  leaves the front away in one curve down to a low point behind,
  once more from the "back" with a slit `open`, and a lining `by` -2. A belt lies over where it begins; edge it with a cord of 5 millimetres round each rim,
  `lift` 1.5, made before the `surface` SHELL: a thin one sinks into a thick edge.
- Drawn folds are all alike and look like sheet metal, however good the drawing. So pose the figure, then `settle` what hangs, from the inside out: petticoat
  (`keep` 0.85), skirt onto it (0.35), front panel onto the skirt (0.4), coat tails onto all of them (0.6, with a little `wind`; less than 0.4 and they lose
  their fullness). Its folds then run from the waist, lean on the legs
  and make the hem's line. Draw it full and wide first (some 17 deep pleats, `vary` 0.6): what falls gets narrower. Then give the cloth a `finish` with `even`
  0.4, so that the folds throw a crisp shade: with the usual 0.7 they are pale smudges, below 0.3 the light runs down them like wax. `held` keeps what lies
  under the belt as it was cut, or it swells out over that. Cut away what nobody sees only afterwards.
- A gold line that wobbles is the first thing that looks amateur. A trim follows every ripple of the edge it lies on, so draw the edge even before you trim it:
  `edges` EVEN over the long front of a coat (`by` as wide as two or three folds), far less over a hem, whose waves are the ends of its folds; where two
  stretches meet, a third across the join. End each stretch at a corner, or the tail gets round like a bib.
- A border makes a hem look tailored: `paint` with `rim`, a dark band 25 to 35 millimetres wide after a gold one 5 wider, so that a fine gold line stays inside
  it. Paint it before the cloth falls; stars and emblems after, each from a view square to the cloth where it sits, or a fold smears it.
- Where one layer hangs over another, paint its shade: a crisp band a hand's width or less below the hem (MULTIPLY, a pale violet on white): one stroke along
  the hem itself, `on` what lies under it with `spill`, twice as wide as the shade, for drawn as an area it is ragged at every notch. And on the skin a `faces`
  COVER in the tone of its shadow. Without it a skirt floats over the legs.
- A long glove or gauntlet leaves a hand's breadth of bare forearm below the elbow, no wider than the arm and 4 millimetres, its mouth flared by 10 at most:
  nearer to the elbow or wider, it hides the joint once the arm bends, and the arm looks like a hose in a pipe; much shorter, it is a mere wristband. Its
  colours are painted on one tapered piece: a cuff, a band and a bracelet one behind the other cut a forearm short.
- What sits on a forearm or a shin (sleeve, cuff, rims, stone) is tied as one `stiff` piece, and ends two fingers' breadth short of the wrist: over the wrist it
  tears as the hand bends. A sleeve's hem and an armband lie on the arm; a ring with air round it reads as a hoop.
- A cuff ends in a wide flare or a clean ring. A point drawn out at the elbow looks like a second thumb.
- Arms look best in a long sleeve of two parts, which is also what hides a joint. A close one runs over the elbow from the middle of the upper arm: COVER, made
  before the pose; once the arm is bent, paint two wedges of pale shade that start broad at the inside of the bend and run out to a point halfway across (dark
  ones look like a zebra's). A wide one hangs from the middle of the forearm:
  a `revolve` along the forearm, made on the posed figure, with 6 or 7 `pleats`, `vary` 0.5 and `hang` of about a quarter of the forearm, a lining COVER (`all`,
  `by` -2) in another colour, a thin rim, and a dark band where it begins. It ends well before the hand, so that the narrow wrist shows: a cuff that reaches the
  hand makes that a ball. Turn that forearm a little towards the viewer, so that one looks into the lining.
- The back is what a player looks at most, and it is judged like the front: the same dye, the same trims, the same motif, and one worked piece of its own to
  look at. Under long hair that is the waist: a bow of two leaves with a clasp on the belt, two long sashes and two short leaves falling from it over the coat.
  Above it a yoke cut
  in points across the shoulders and a laced placket down the middle; in the hair a bow of the same leaves with ribbons of uneven length. A plain back with a
  slit in it looks unfinished, however good the front.
- Build it with the hair out of the way: `look` with `without` the hair, the bow and the ribbons, and draw in that view, or what you lay `onto` the coat lies on
  the hair.
- Embroidered cloth is made in a tailor's order: a smooth cone (no `pleats`), its hem cut in points and its slit `open`, dye, border and gold lines along the
  edge, the pattern, the lining and the trim, what is sewn on it; then `pleat`, then the pose, then `settle`. Cut or painted after it is pleated, a hem is
  ragged and a circle is broken by every fold.
  A large emblem still needs a quiet place: try a few values of `seed` until no deep fold runs through it.
- What lies over folds (a sash, a long leaf) is named in the `with` of the coat's `settle`, with its rims: it lies on the crests alone and goes along evenly.
  Afterwards `clear` it off the coat by a pixel or so, cloth and rim in one step.
- What goes round (belt, cuffs, hems, collar, choker, garter) is a `band`: one line across the thing. Every hem and cuff gets one, in the accent colour, thin.
- Measured on five costumes of such games: their gold is dull and pale, a saturation of 0.25 to 0.30 in the picture (paint it `#c6a878` or a little greyer;
  `#e3b04b` comes out at 0.6, toy brass), and its rims are 0.2 to 0.3 per cent of the figure's height wide, 4 to 5 mm, with a finer line than the cloth
  (`finish` METAL, `width` 0.35).
  Rims twice as wide, lined on both sides, are what makes a costume look cheap.
- The cut makes it rich, not the number of things. A hem that ends level is a tube: let the skirt end in `petals`, two rows with the second turned by half a
  petal and one tone paler, over a petticoat whose hem has one small scallop to each pleat (`petals` as many as `pleats`, a `cut` of about 1 cm, `tip` 0.1).
  The same cut again, small, at the cuffs and as a cap over a puffed sleeve; a front panel is a long leaf (`cloth`, its last line drawn to a point); a belt is
  drawn to a point above and below its clasp.
- One dye runs through all of it: `gradient` over the whole length, from night at the waist to nearly white at the hem, the other way on the coat's tails, the
  same tones on bow, sleeve caps and stockings. A flat colour from edge to edge looks unfinished.
- Pattern is line work that follows the cut: `paint` with `rim`, a line of 2 mm some 12 mm inside the edge and a finer one beside it; then one star over each
  point, or a few small ones joined by hairlines, one theme for the whole figure. Stars strewn about at random look like stickers.
- One worked piece at each place where one looks, of two or three forms: a crescent, a star and a stone for a clasp, a stone in a ring for a stud. A large plain
  metal shape wants an inlay: COVER on it `by` 1 pixel, in a dark dye, with fine marks and stars; as a thing of its own it has a picture fine enough for them.
- Every edge has thickness: `surface` SHELL. Along every open edge a `trim` in the accent metal, 4 to 5 mm wide; that alone makes a costume look made. Then two
  or three
  small rich things where one looks: a brooch at the collar, a buckle, a row of buttons (`trim` with `what`), a chain with a charm, a bow or an ornament in the
  hair.
- Then `finish` each by what it is made of: METAL trims, CLOTH or SILK, LEATHER boots and gloves, GEM stones. Three or four materials that answer light
  differently are half of the look of such games.
- Cloth falls from where it is held (shoulder, elbow, belt): few folds, long and tapering. `finish` draws the shade of modelled ones as wedges with a clean
  border; where a smooth cloth wants one, `paint` a stroke of MULTIPLY whose `width` runs from 13 mm to nothing, begun under a belt or in a notch: one that
  begins in the open is a scratch.
- What hangs in front (a cravat, a bow, a brooch) keeps the depth of the cloth it is fixed to. With a pixel as `depth` each lands on the one made before it:
  give all of them one pixel beside them, where the cloth shows. Look from `az60` too, for from the front a bow that floats a hand's breadth away looks right.
- A shoe is a `block` from the "top" by its sole, with its side from the "right"; a sole and a heel are two more. A boot's shaft is a third `block`, from the
  front and the side, FUSEd with the shoe: stacked tubes never look like one boot. Emblems, stars and seams are painted on, in the trims' colour.
- Boots and gloves are read by their parts: a sole and a heel of another tone, a toe cap, a cuff that fits the arm. A cord or a vine that winds round a pole
  takes the pole's name as its `depth`: without it, it winds beside it. The under side of a sole is lighter than its edge and a heel ends in a small metal tip,
  or a raised foot is one dark slab from behind.
- A high boot is one long shape with few breaks: a rim with an emblem under the knee, high over the shin and low behind; a slim strap at the ankle; one seam
  over the instep. A turned cuff that stands off is a bucket. Its back is of another colour from the knee to the strap, and a counter cups the heel, or from
  behind it is an empty tube.
  Laces are thin (2 to 3 mm), six crossings with an eyelet at each end, and stop above the strap: thick cords laid on top are the first thing one sees of the
  figure. An outer line of the calf that stands out 10 millimetres past the knee looks bowed.
- A boot ends a hand's breadth below the kneecap, its rim close to the leg: a rim or a star on the joint hides the knee, and the leg is a post. The knee itself
  is a low swell in front (`limb`, FRONT 6 mm at 0.98, `long` 0.12, `wide` 0.3), one soft lighter plane on it and one thin dark crescent under it.
  Brackets round it, a second highlight or an ornament there look like a pad sewn on, and hollows of more than 3 mm above and below it make the outline lumpy.
- Repeat one motif in three sizes. Put one thing on one side only.

## props
- Overstate: thicker, more tapered, more curved than the real thing. Then bevel every edge (`edges` BEVEL with `sharp`), wide on large
  pieces; no edge in such a game is a knife's.
- Large, middle, small, as with hair. Rock and stone are flat facets with crisp edges and rounded corners, not noise: cut a
  coarse BALL (`cells` 3) with ten or so `slice` from five sides, `surface` FLAT, BEVEL the sharp edges, then paint it dark, the faces that look UP light,
  and moss in `dabs` on top. No two rocks of a group from the same side.
- Nothing floats and nothing only touches: push things a little into what they stand on.

## portrait
A finished character in a finished picture: she stands in a meadow with a staff, before hills and firs, in the light. Five calls after the first look, on an
empty file, in a minute or two. Run it as it is; then make it yours. Nobody has to be modelled, painted or bound to bones for it, for `figure` does all that in
one step.

First the view, that all pixels below are of. On its answer's `view` do the five parts, one `do` each; `draw` can stay false.
```json
{"stand": [-1.7, -5.6, 1.15], "toward": [0.05, 0, 0.93], "lens": 92, "size": [900, 1200]}
```
1. The ground and its colours, the sun from the left, the shadow of a cloud on the far meadow, the sky: pale at the horizon and soon blue, for a lens this long
   shows no more of it than its lowest tenth, and a white glove needs the blue behind it.
```json
[
  {"do": "add", "kind": "PLANE", "name": "Ground", "at": [450, 1130], "metres": [400, 400], "cells": 400, "colour": "#7f9a4c"},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#7f9a4c"},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#b0a856", "grain": 1, "grain_size": 128, "opacity": 0.6},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#55803f", "grain": 1, "grain_size": 72, "opacity": 0.6, "seed": 3},
  {"do": "light", "side": -52, "height": 37, "colour": "#fff0d0", "shade": "#6f78bd", "haze": 260, "haze_colour": "#a4cdec", "vivid": 0.25, "bind": 0.6, "clouds": 0.3, "cloud_size": 40, "sunlit": [[450, 1000, 900]], "shaded": [[130, 580, 420], [830, 574, 420]]},
  {"do": "sky", "colours": [[0, "#d9eef2"], [0.05, "#a9d6f1"], [0.12, "#6cb0ea"], [0.3, "#4688d8"], [1, "#2a5cae"]], "texture": 4096}
]
```
2. What is far, pale in the haze and low, clouds too, so that head, hand and staff stand before the plain sky.
```json
[
  {"do": "land", "on": "Ground", "path": [[-100, 508], [200, 505], [500, 508], [1000, 504]], "width": [30, 20, 34, 26], "by": 14, "soft": 30, "rough": 0.5},
  {"do": "fir", "at": [[60, 512], [130, 516], [210, 511], [700, 512], [770, 518], [850, 512]], "tall": [120, 170, 90, 110, 190, 140]},
  {"do": "cloud", "kind": "CUMULUS", "path": [[560, 470], [700, 440], [960, 430]], "width": [90, 190, 260], "much": 0.8, "seed": 3},
  {"do": "cloud", "kind": "CUMULUS", "path": [[-60, 470], [90, 460], [240, 490]], "width": [200, 130, 60], "much": 0.75, "seed": 5}
]
```
3. She herself. This one step is the character; all the others are the picture round her.
```json
[
  {"do": "figure", "name": "Mira", "at": [450, 1090], "colours": "NIGHT", "hair": "LONG", "skirt": "SHORT", "mood": "SMILE", "stance": "GREET"}
]
```
4. What only she has: a staff, drawn in the same view beside her, `depth` a pixel at her feet, so that it stands where she does. Then the hand that hangs at
   that side takes it: `at` is `hand_l` of the `joints` that the figure's answer told.
```json
[
  {"do": "draw", "path": [[650, 1086], [650, 700], [650, 318]], "width": [10, 13, 10], "section": "ROUND", "name": "Staff", "colour": "#2b3158", "depth": [450, 1090]},
  {"do": "revolve", "profile": [[650, 302], [663, 306], [659, 318], [656, 330], [661, 338], [650, 341]], "axis": [[650, 302], [650, 341]], "name": "StaffGold", "colour": "#c9a25e", "depth": [450, 1090]},
  {"do": "band", "path": [[640, 372], [660, 372]], "width": 5, "thick": 3, "on": "Staff", "name": "StaffRing", "colour": "#c9a25e"},
  {"do": "band", "path": [[640, 1066], [660, 1066]], "width": 20, "thick": 3, "on": "Staff", "name": "StaffFoot", "colour": "#c9a25e"},
  {"do": "draw", "path": [[686, 190], [650, 176], [612, 192], [596, 233], [612, 275], [650, 296], [690, 280], [706, 246]], "width": [2, 11, 19, 23, 23, 19, 11, 2], "section": "ROUND", "ends": ["POINT", "POINT"], "name": "StaffMoon", "colour": "#c9a25e", "depth": [450, 1090]},
  {"do": "poly", "faces": "HULL", "points": [[656, 203], [671, 236], [656, 269], [641, 236], [656, 236, 12], [656, 236, -12]], "name": "StaffStone", "colour": "#59d3cf", "depth": [450, 1090]},
  {"do": "gradient", "on": "StaffStone", "from": [646, 205], "to": [668, 266], "colours": ["#e6fffb", "#6fe0dc", "#2f9fc4"]},
  {"do": "paint", "on": "StaffStone", "area": [[656, 203], [671, 236], [656, 269]], "colour": "#2b8fc0", "opacity": 0.45, "softness": 0},
  {"do": "merge", "on": "StaffGold", "with": ["StaffRing", "StaffFoot", "StaffMoon"], "op": "JOIN"},
  {"do": "finish", "on": "Staff", "kind": "LEATHER"},
  {"do": "finish", "on": "StaffGold", "kind": "METAL"},
  {"do": "finish", "on": "StaffStone", "kind": "GLOW", "throws": 0.6},
  {"do": "pose", "on": "Mira", "at": [586, 559], "to": [650, 590], "holds": "Staff", "toward": [600, 700]}
]
```
5. Grass, last, for it grows round what stands there; her boots press it down.
```json
[
  {"do": "meadow", "on": "Ground", "tall": 0.15, "much": 1.4, "flowers": ["#ffffff", "#f3c84a"]},
  {"do": "tread", "on": "Meadow", "by": "Mira_Boots"}
]
```
Then `look` with `mode` LIT and `grid` false, and `picture` for a file of it. For a larger one save the file, open it in a new Blender and look there: this one
may lack the memory after all that was built in it. `{"do": "camera"}` leaves the view in the file as its camera, for a render in EEVEE.

A forest's edge behind her instead of the hills: do this as the second part, and give `light` in the first one `haze` 90 and no `shaded`. The two broad trees stand beside the
picture and reach into it; the firs stand 40 m off, the bushes 20.
```json forest
[
  {"do": "fir", "at": [[60, 592], [205, 586], [330, 590], [585, 588], [730, 592], [850, 586]], "tall": [640, 520, 440, 470, 610, 540], "colours": ["#2b4f4c", "#4f7a5a", "#8aa05c", "#cdbf74"]},
  {"do": "tree", "at": [[-150, 690], [985, 680]], "tall": [1150, 1050], "seed": 3},
  {"do": "tree", "kind": "BUSH", "at": [[95, 655], [235, 640], [690, 642], [820, 660]], "tall": [120, 80, 90, 130], "seed": 5}
]
```

Make it yours, in this order, a look after each:
- Who she is: `undo` back to before the third part and do it with other words, or do it first on an empty file, without `at`, where it takes three seconds,
  until she is right. `colours` by part is what makes her most her own: take three that belong together, a deep one for `main`, a pale one for `light`, a strong
  small one for `gem`, and hair that stands apart from `main` in lightness. White gloves on a pale arm read as bare skin: give `GLOVES` a colour of their own,
  and so any other garment. Give her another `name`, and the last step `"by": "Thatname_Boots"`.
- How she stands: `{"do": "pose", "on": "Mira", "stance": "PONDER"}`, then a hand or the head pulled to a pixel: `{"do": "pose", "on": "Mira", "at": [x, y],
  "to": [x, y]}`; its answer says where the `joints` are in the picture. Her hair and skirt follow by themselves. A leg raised high (LEAP, SIT, KNEEL) comes out
  of the skirt as through a slit; leave the PETTICOAT off there.
- What only she has: change the staff's head to what she is (flames, a leaf, a cog), or draw a sword, a lantern, a book in its place; `holds` works for all that
  is thin enough for a hand. On her: a cape, an earring, a crest painted on `Mira_Panel`, from the topics `clothes` and `painting`. That, more than any colour,
  makes her a character. `box` round the place first. A later `pose` with `"wear": []` leaves loose things where they are, such as a flame over her palm.
- Her face from near: `box` round the head, 600 pixels across it.
- Several: one `figure` step each, with a `name`, an `at` and colours of its own. Two of them take twice the memory of one's pictures, so keep to a few.
- Into a landscape: do `guide("valley")`, and before its last part this third part, `at` a pixel of the near bank, `[740, 640]`: so the grass grows round her.
  There she is small. Her `place` in the answer, `[x, y, z]`, tells where to stand for a picture of her: `look` with `stand` `[x - 1.2, y - 7.5, z + 1.5]`,
  `toward` `[x + 1.6, y, z + 1.25]`, `lens` 42 and `size` `[1280, 720]` has her on the left third and the land beside her.
A man, a child, an animal or bare arms are not in it: for those begin with `agent_create` or `agent.hero`, and the topics `character` and `creature`.

## valley
A whole landscape in five calls: a river that winds from far mountains between two cliffs, woods, grass, flowers. Run it as it is, on an empty file, and you
have a finished picture in a minute or two; then make it yours.
It is faster and better than to begin from nothing: all the order, the sizes and the colours in it are ones that worked. The steps name what they make, so one
part can be done again without the others.

First the view, that all pixels below are of. On its answer's `view` do the five parts, one `do` each. While you build, `draw` can stay false; look in LIT after
each part once you change anything.
```json
{"stand": [0, -60, 7], "toward": [0, 40, 0], "lens": 30, "size": [1280, 720]}
```
1. The ground and its colours, the sun, the sky, clouds. A PLANE on an empty place lies at height 0. The meadow takes its colours from this paint, so patches
   here are patches there. The light comes before any rock, for the cliffs turn their walls to it.
```json
[
  {"do": "add", "kind": "PLANE", "name": "Ground", "at": [640, 480], "metres": [1000, 1000], "cells": 450, "colour": "#7f9a4c"},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#7f9a4c"},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#b0a856", "grain": 1, "grain_size": 128, "opacity": 0.7},
  {"do": "paint", "on": "Ground", "all": true, "colour": "#55803f", "grain": 1, "grain_size": 72, "opacity": 0.6, "seed": 3},
  {"do": "light", "side": 62, "height": 34, "colour": "#fff0d2", "shade": "#8791b4", "haze": 900, "haze_colour": "#b9cfe2", "vivid": 0.2, "clouds": 0.25, "cloud_size": 70},
  {"do": "sky", "colours": ["#e9efe9", "#a9cdea", "#5b95d6", "#3a6fb8"], "texture": 4096},
  {"do": "cloud", "kind": "CUMULUS", "path": [[448, 264], [656, 200], [872, 240]], "width": [96, 184, 88], "seed": 21},
  {"do": "cloud", "kind": "CUMULUS", "path": [[264, 120], [352, 88], [456, 112]], "width": [40, 80, 32], "seed": 5}
]
```
2. What lies far off: a mountain (`outline` is its skyline, `depth` how many metres away), and low hills before its foot, or it ends in a line drawn with a
   ruler.
```json
[
  {"do": "form", "name": "FarPeak", "depth": 620, "outline": [[376, 314], [432, 254], [472, 240], [502, 186], [534, 168], [560, 197], [594, 210], [616, 165], [650, 120], [677, 157], [694, 171], [720, 226], [760, 245], [782, 280], [848, 315]], "thick": 208, "smooth": false, "colour": "#9ea6b4"},
  {"do": "rock", "on": "FarPeak", "kind": "MASSES", "size": 21, "ledges": 0.3, "rough": 1, "strata": 0.25, "faces": 30000},
  {"do": "land", "on": "Ground", "path": [[-48, 320], [256, 315], [448, 311]], "width": [24, 19, 3], "by": 9, "soft": 32, "rough": 0.4},
  {"do": "land", "on": "Ground", "path": [[832, 311], [1040, 314], [1328, 320]], "width": [3, 19, 24], "by": 8, "soft": 32, "rough": 0.4},
  {"do": "finish", "on": "FarPeak", "kind": "ROCK", "moss": 0.3}
]
```
3. Two cliffs as a frame, the one cut by the picture's edge, the other lower and farther off. Another `seed` is another cliff: try three or four, `undo` between
   them.
```json
[
  {"do": "cliff", "name": "LeftCliff", "foot": [[-64, 384], [144, 370], [352, 342]], "top": [[-64, -24], [88, 32], [176, 20], [264, 120], [352, 240]], "colour": "#a59a8c", "seed": 10},
  {"do": "cliff", "name": "RightCliff", "foot": [[872, 326], [1064, 336], [1344, 346]], "top": [[872, 256], [928, 188], [1032, 160], [1136, 88], [1344, 48]], "colour": "#a59a8c", "seed": 2},
  {"do": "finish", "on": ["LeftCliff", "RightCliff"], "kind": "ROCK", "moss": 0.6}
]
```
4. The river, from where it comes to where it goes; past the picture's edge at the near end. `width` is in metres. Curves that swing wide, or from this low it
   is a straight line.
```json
[
  {"do": "river", "on": "Ground", "path": [[616, 318], [720, 326], [824, 339], [768, 358], [608, 386], [528, 428], [560, 488], [448, 576], [200, 664], [-64, 736]], "width": [13, 12, 11, 10, 9]}
]
```
5. What grows: firs in groups of unlike height, fewer and smaller towards the distance; one large tree near at an edge; bushes at its foot; the grass last, for
   it stands on all that is there.
```json
[
  {"do": "fir", "at": [[884, 352], [912, 362], [952, 357], [988, 370], [400, 362], [436, 357], [472, 352], [512, 336], [534, 334]], "tall": [60, 88, 72, 104, 64, 84, 56, 32, 42]},
  {"do": "fir", "at": [[608, 314], [627, 313], [803, 318], [824, 318], [160, 310], [181, 312], [336, 314]], "tall": [19, 26, 21, 29, 32, 42, 29], "colours": ["#1f3a35", "#2f5546", "#4a7354", "#7d9a66"]},
  {"do": "tree", "at": [[1224, 632]], "tall": 560, "seed": 3, "bend": -0.3},
  {"do": "tree", "at": [[832, 400], [264, 416]], "tall": [80, 136], "seed": 8, "colours": "OLIVE"},
  {"do": "tree", "kind": "BUSH", "at": [[1032, 640], [1120, 584], [240, 480], [808, 448]], "tall": [56, 72, 48, 32], "seed": 4},
  {"do": "meadow", "on": "Ground", "flowers": ["#ffffff", "#f3c84a", "#d98ab8"]}
]
```
Then look in LIT, and larger for the end: `look` with that `view`, `box` [0, 0, 1280, 720] and `size` 1920. That takes about 4 GB of free memory, 1600 wide
about 3, and with less it says so and draws rougher edges. One Blender at a time.

To make another place of it, change these first, and look after each:
- The view: `stand` higher (12 to 20 metres) shows more of the river, lower (2 to 4) makes everything tower. The pixels below the horizon mean other places
  then: draw the lines of parts 2 to 5 anew, on the picture.
- The hour and the season, tried as an autumn evening: `light` `side` 75, `height` 11, `colour` #ffc98a, `shade` #7a739f, `haze` 700, `haze_colour` #e6c3a6;
  `sky` `colours` #ffdca6, #f0b48f, #b395b0, #5c6fa8; the clouds `colour` #fff0d8, `shade` #c9a2ab; the ground's first colour #a08a48 and its third #7f7f3f; the
  trees `colours` AUTUMN.
  The sun stays beside you or a little behind you (`side` 50 to 110): with it before you, all you see is in the shade, and that needs more, which the topic
  landscape tells.
- The rock: `colour` and `seed` of the cliffs, their `foot` and `top`.
- A landmark, off the middle, against the bright sky, with a path or the river that leads to it: that is what makes it a place and not a kind of place. See
  below.
- A road: `paint` a `path` on the ground in the colour of its earth, `width` from narrow far off to wide near by, softly (`hardness` 0.6), a second time
  narrower and lighter; then `meadow` with the same path as `bare` and the same width as `bare_width`. Paint it before the meadow is grown.

A landmark is built, not drawn, and thirteen kinds are there already: WATCHTOWER, CASTLE, TEMPLE, CHAPEL, STONE_CIRCLE, AQUEDUCT, OBELISK, LIGHTHOUSE, WINDMILL,
TORII, PAGODA, GATE, PYRAMID, whole or as overgrown ruins. In a script, or with the tool that runs Python, after part 4 and before the trees:
```python
from agent import hand, landmarks
at = hand.places_at([[330, 352]], view, on="Ground")[0]  # the place in the world under that pixel
landmarks.make("CHAPEL", at=at, turn=30, ruin=0.5, overgrown=0.6, seed=1)
```
They have their own colours and need no `finish`. Put it where no tree of part 5 hides it, 60 to 100 metres off, its top above the horizon: close by its ivy
shows its square leaves. `agent.building` makes houses (`agent.docs("building")`).

What is not there, a bridge for one, you build of its stones with `bmesh`, and then every step works on it by its name:
- `hand.places_at(pixels, view, on="Ground")` says where the shores are and how wide the river is there, `level=` in place of `on` gives places at that height,
  as on the water; `hand.pixels_at(places, view)` goes the other way, to aim a step at what you built.
- Every block a box of its own with its corners moved by 1 to 3 % of its size, no two courses of one height, the joints of one over the middles of the other;
  the stones of an arch as wedges, a few standing out; caps that jut out over walls, feet wider than their piers; something broken or missing. A few hundred
  blocks in one mesh are plenty.
- `paint` `all` in the stone's colour, then again with `grain` lighter and darker, `finish` ROCK with `moss`, and ivy or grass at its foot. Let it stand half a
  metre in the ground.
- River and bank first, then the bridge, then trees and the meadow, or they grow on it. The water mirrors it by itself.

What goes wrong most: too much in it. Leave the middle ground calm, and one side heavier than the other.

## landscape
Do not begin from nothing: `guide("valley")` has a whole landscape as steps that run as they are. What follows is for changing it, and for what it has not.
The order that works, each step looked at in LIT before the next:

1. A PLANE of 600 to 900 metres with `cells` 450 as ground. Compose from an eye 2 to 5 metres up (`stand`, `toward`, lens 24 to 35) that looks a little down on
   the middle ground: from there a
   lake, a path and a valley show as shapes; from a low eye they are lines. Work in that view; shape the ground from the "top", where a pixel is a place on a
   map.
2. `land`: a lake's bed 4 to 6 metres down with coves and a tongue of land, never an oval; low hills behind; knolls near by. Then `sky`, `light` (from the side,
   35 to 45 up, so that every rock has
   a bright and a dark side; `haze`; `vivid` 0.1 to 0.25) and `cloud`.
3. (In one step each now: `cliff`, `river` with its bed and banks, `fir`, `tree` for broad trees and bushes, `meadow`. Take those first, and what points 3 to 8
   say of doing it by hand for what they do not give.) Cliffs as frame: one tall at a side, cut by the picture's edge, another lower across from it, each a
   `form` with an uneven stepped outline; behind them two to four pale pillars or mountains, bluer the
   farther. Then `rock`, `size` a quarter to a sixth of the cliff's height, `ledges` 0.3, `strata` 0.8 (its layers run on through all of it, and few blocks
   stick out): try four or five `seed`s in CLAY and keep the one with the best outline, and `finish` ROCK (`edges` 0.4 for the far ones). A cliff in the middle
   distance is one step, `cliff`, and so is what goes on behind a peak, which else ends in the sky. The one the eye rests on: solids of your own and `kind`
   CRAGS, as in the picture from high up, below; judged blind beside it, `cliff` lost close by ("flat panels, a blockout").
4. `water`, `at` a pixel of the shore; foam finds what you put into it afterwards. A `fall` needs a source: hew the cliff as two or three forms
   of other heights that stand side by side (`rock` each, its own `size` and `seed`), JOIN them, and start its path back in the notch between them, higher than
   its lip. A thin one far off.
5. One landmark, off the middle, against the bright sky, a quarter to a third of the picture high, darker or lighter than what is behind it. Give it a view of
   its own to build it in (`stand` the same, a long lens):
   hewn blocks with gaps, three sizes, one part broken, steps at its foot; `finish` ROCK for stone, METAL for inlays, GLOW for signs, and a core in facets of
   four tones with thin white lines along their edges.
   Behind a ring of separate stones a plain dark slab, or the sky shows as slivers between them.
6. Where one stands: `faces` SEPARATE the near ground as a thing of its own, `detail` SUBDIVIDE it twice, and paint it from the "top" with `through`: three
   greens laid over each other with `grain` 1 and a large
   `grain_size` (20 to 70 pixels), sand along the shore, a path that winds in an S to the water, wider and narrower, its edges and pebbles in `dabs`.
7. `coat` it with a tuft of five or six blades, drawn as `poly` from close by: `tilt` 0.93, `toward` UP, `turn` 180, `vary` 0.35, `tips` a light yellow-green
   (or the blades vanish in the ground
   they take their colour from), `sheer` 0.3 (with the sun in front the meadow glows), 8,000 to 10,000 on each side of the path and as many again near by, none
   on the path, `drifts` 0.6 so that
   it is not mown. Ivy the same way: single leaves, `toward` DOWN along a few `path`s that branch, not all over a wall, and one `do` for each, as a stroke that
   misses the rock takes back all of its call. Longer clumps at the foot of stones and knolls. Flowers in drifts of one colour each (`scatter` along a `path`),
   not evenly.
8. Trees in groups of three to seven at different sizes: on ledges (`where` FLAT), behind the landmark, at the far shore, one large at the picture's edge.
   Boulders (`form`, then `rock` with `size` as wide as they are: one mass, not a heap) in the shallows and along the shore, `sink` a little;
   those on the near bank as high as a person's hip or more, or the grass before them hides them all.
   `paint` and `coat` `where` FLAT with green on the rocks: grass on ledges ties them to the land. UP runs down their slopes too, and looks like paint.
9. Lead the eye: a path that ends at the shore wants to go on, as slabs or a jetty through the water to the landmark's steps, in pairs of posts that get
   smaller, a few of them broken or gone.
10. Shadows of clouds (`light` with `clouds`) part a wide green, but the near ground and the figure stand in sun: `sunlit` keeps the landmark and the way to it
    bright, `shaded` lays the edges of the near
    ground in shadow: the eye goes to the brightest warm place. A great mass near by never lies in shadow as a whole: a cliff that fills a third of the picture
    is a grey wall then, however well it
    is hewn. Let the sun reach it at a slant (`side` 10 to 30 on the other side than the cliff stands). Then `cloud_seed` for the rest.
11. A figure on a knoll near by, for scale, about a sixth of the picture high.

The picture a game shows of its world is mostly another one: evening, from high up, against the light. What makes it:

- Eye 30 to 40 metres up on a spur, the ground 1600 metres wide. Six depths: the grass and the figure (5 to 9 metres off, a quarter of the picture high, seen
  from behind), tops of firs just below the edge (80 to 120), a dark cliff that frames one side
  (100), the valley with river, woods and ruins (150 to 400), the landmark on its rock (600), mountains (1400 and more). Draw each in the one view you compose
  in, with its `depth` in metres.
- The sun low in the picture, behind the landmark or in its opening (`light` with `at`, `colour` #ffd9a0, `shade` a blue #5a6cb0, `strength` 1.15 to 1.75,
  `haze` 2200 to 3200, `beams` 0.5, `rim` 2, `rim_width` 3, `bind` 0.85, `glow` 0.35). `haze_colour` and the mist's `colour` a lavender (#a79bb6, #bca9b8): what
  is far
  goes cool, and warm by itself round the sun. Left to the sky's colour, all the land turns yellow.
  With such a sun nearly all one sees lies in shade, and it has to look so: the first thing an eye trained on such pictures finds is a cliff, a ledge or a back
  that is lit from where the camera stands, under a sun that is behind the scene.
  Measured on released pictures against the sun, in lightness from 0 to 1: near rock 0.16 to 0.19, the ground 0.3, only what the sun lies on 0.55 and more. So a
  weak, muted `fill` (0.55, a dusty rose `#c08f98`) that parts the planes of rock without lighting them, a warm one lays a second sun on them;
  `bind`, or the figure keeps the bright shade of its own look; and light on edges, which shows only against something darker than itself. The figure stands in
  the sun, in the largest `sunlit` place of the near ground, and round it two or three broad `shaded` ones at the picture's edge (a third of its width each),
  and a few longer blades over its soles (`coat` in a small `area` before each foot): a figure whose shoes are seen whole stands on a meadow, not in it. No
  petals or sparks before dark rock: there they are faults of the picture.
  The figure's own shadow is what binds it to the ground, and the first thing people see (two of them said of a picture that AI reviewers had praised: "blocky",
  and "they don't sit right with the character"). It must be its own, whole and plain to read. A sun as low as 10 degrees
  leaves only two stripes of its legs: let the light come from 20 degrees up and some 10 to the side of the sun one sees (`cast_side`, `cast_height`), and hips
  and skirt lie on the grass too. No small or long `sunlit` and `shaded` places near it: patches of shade that nothing casts look like stains, however well they
  part a wide green.
  Where two pieces of ground meet (turf, and the fringe over the rock) their colours must meet as well: look in FLAT, where a step shows that passes for a
  shadow in LIT, and paint the one towards the other with a `softness` of 40 pixels or more.
  Only on the ground near by, whose grass breaks their sides: on a meadow a hundred metres off the same streak is a bright strip with the sides of a ruler, and
  is taken for a fault in the picture. There round, wide places.
  The `fill` comes from the side or a little from behind you (`fill_side` -80 or 80), never from beyond the rocks: then every plane that faces you is black, and
  a ledge a heap of dark boxes. Moss ties such a ledge to its turf: `paint` `all` `where` FLAT with `grain` 0.9, `grain_size` 70, `opacity` 0.75, and once more
  finer and paler.
  Conifers against the light are dark olive, not mint: `paint` `all` with `blend` MULTIPLY, a brown and `into` VERTICES, where leaves and blades have their
  colour, takes the green out of them (`#cead9b`), out of a turf that is too loud (`#f3ddda`), and the violet out of a gravel bank (`#f9d7ad`). What a figure
  holds needs its thickness too: a staff of a few pixels is a thread.
  `shadowless` for the landmark and its rock lets the sun into the valley. Not for hills with slopes to the sun: what casts no shadow has none on itself either,
  and they glow in streaks.
- `mist` at the valley's floor (`half` 170 to 190, `patches` 0.75) with firs, piers and the landmark's rock standing in it.
- The cliff that frames the picture is drawn, not found: no `seed` gives it its great forms. Six to twelve solids (`poly`, `faces` HULL, `space` WORLD or
  `nearer`, `foot`, all in one thing by `on`), of very different size, that stand in one another. Their plan is a saw's edge:
  from solid to solid one wall looks at the glow of the sky and the next one away from it, so that each is plainly warm or plainly dark, with one clear edge
  between them. Walls lean, corners stick out as noses (one overhang at least), tops step up into the picture's edge at uneven heights, two or three of them
  deep enough for grass and trees.
  Draw each solid by three corners of its top (left, nose, right; the nose 10 to 18 metres nearer to you) and carry it 24 metres back: two plain walls that meet
  in one upright edge, one towards the glow and one away from it. Eight or ten corners each make a rounded lump of clay, whatever `rock` does with it
  afterwards.
  Then few and wide: three terraces, each as wide as the whole cliff, each stepping out before the one above it, so that a shelf with grass and bushes runs
  across the full width between them; one peak on top, a low block or two at the foot. Tops fall by 10 to 20 degrees towards the open side, feet stand out by a
  tenth to a fifth of the height.
  Corners cut off aslant, and a low shoulder or two on each terrace, half and a quarter as high as its wall: straight walls with level tops are a stack of
  boxes, however they are hewn.
  Four upright masses side by side were "stacked boxes" with level joints and "vertical slabs" without any: what parts them has to be a shelf that crosses all
  of them, not a line in the stone.
  But terraces of one height with one fringe of grass on each are "stacked shelves". Better than those: wedges that lean on one another. One great upper block,
  half the height of the cliff, that overhangs a lower one and throws one joined shadow on it; on it a ridge aslant, not upright, that parts a middle tone from
  a dark one; a lower one that leans the other way; one slab that slid off and leans at its foot; two shelves in all, at uneven heights, and bare rock between.
  Give every great block one plain warm side: a front corner at its left (the side of the glow), and from there a wall that runs straight back between your line
  of sight and the way to the sun, so that you see it 30 to 40 pixels wide and the sun lies on all of it. A wall within some 6 degrees of edge-on to the sun is
  told of by `rock` when it is hewn: there the light lies in streaks, like wax that ran; turn it 10 degrees and more, to the sun or from it.
  Look at the drawn wedges in LIT before anything is hewn, as small as the viewer will see them: three tones in large shapes have to be there already. The great
  planes have to be in the drawing; no `rock` puts them there.
  Then `rock` with `kind` CRAGS, `size` 62 on terraces, 85 (a quarter of the great block) on wedges, `rough` 0.75, `ledges` 0.1 to 0.15: it leaves the walls
  plane and breaks them in large, middle and small. Six or seven `seed`s in LIT, and keep the one with a few calm planes among the breaks.
  BLUFF is calmer and lets the light read at a glance, but two reviewers who saw a cliff of each kind side by side called the BLUFF one "smooth slabs that sag
  like clay" and took the broken one, for all its poorer light.
  With the sun behind the scene the walls that face you are in shade: `paint` `all` `where` SIDE, `facing` 75, `blend` MULTIPLY, `#8c8da6`. Until then every
  reviewer called them too bright. A single dark tree before them needs light on its crown (a `sunlit` place, no `shaded` one near it), or it is a hole.
  A pale stone (`#b0acb2`, warm and cool patches of `opacity` 0.4 over it) where the walls look all one way: on a dark one no plane differs from the next. With
  one side of each block in the sun a darker one (`#8d8789`) parts them better.
  No paint `where` EDGE on great rock: laid wide along upright breaks it makes folds in clay of them. Leave the edges to the light and to `finish` (`edges` 0.1,
  `corners` 0.3 to 0.5), and `where` CAVITY at 0.3. `texture` 4096 for a cliff that fills a third of the picture: a texel larger than a pixel is a blur that no
  paint mends.
  Solids that stand side by side at one height are columns, solids apart from one another are boulders in a heap, and without `strata` they stay so. Ground that
  shows between two feet is a gap in the cliff: one more low solid in front of it. Light it with `fill` 0.55, `fill_side` the sun's side, `fill_height` 22 and a
  muted `fill_colour`.
  Then what grows over the edges, or the grass lies on the ledges like strips of carpet: `coat` `where` LIP with a tuft of eight or ten blades (`tilt` 0.35,
  `drifts` 0.7) all along, and again with a few curtains of small leaves on thin strands (`colours` OWN, painted light at the root and dark at the end, `tilt`
  0.05, `drifts` 1) in some places only; `where` CAVITY with the tuft, `toward` UP, for the cracks. A leaf has to be larger than a pixel at its distance.
  Then grass on FLAT, low bushes where a wall meets its shelf, a pair of small conifers on each step, one bent tree against the sky, and what fell from it at
  its foot in three sizes.
- The ledge under the figure: three great solids that overlap (no step-wide blocks: their tops are a floor of tiles and their fronts a wall of boxes), their
  tops 7 centimetres above the ground behind them, `kind` BLUFF, `size` as wide as the middle one, `rough` 0.55, `ledges` 0.1, `strata` 0.35, in the same pale
  stone.
  The ground runs level up to them and ends there in one smooth line, and short grass on it goes as far as the stone: a bare rim two or three hands wide, on
  which the sun lies, is what tells the eye that this is rock. No sheet of turf with a lip over the edge, no fringe of hanging blades: that is a carpet laid on
  stone, however it is broken up. Nothing green on the front of the stones, and no small block beside them that the picture's edge cuts off.
  A ledge seen from above, whose front is in the picture, may overhang instead: the stone 20 to 30 centimetres below the turf, hewn anew from the line of its
  rim, the turf's own edge brown with soil, tufts `where` LIP along a `path` on it in patches of uneven length, and nothing at all for a good part of the rim.
  Flat stones lying loose in the grass before it read as dark lumps.
  With the sun behind the scene what faces you is a tone darker and cooler than the tops: `paint` `all` `where` SIDE, `facing` 62, `blend` MULTIPLY, `#c4c8e4`.
  Keep the tops level: one that slopes away on the side of the sun is a thick white line along the edge, an outline and not a light.
- Rock farther off with `kind` MASSES, its `colour` set from the `form` on, paler the farther: paint laid over a `finish` covers its cracks. `size` a tenth of
  its height, `ledges` 0.35, `rough` 1, `strata` 0.25 at most and 60,000 `faces`; hew
  five or six `seed`s and keep the one with a few great slanted planes and upright cracks. Smaller masses, or beds at even heights from top to bottom, look like
  stacked boxes;
  great ones that stay bare look inflated. LIT pictures chip the faces of what is finished as ROCK by themselves; for a render `paint` a second size of cracks
  (thin dark strokes with `taper` that branch, then `where` EDGE for the light along them). `edges` 0.3 or less in `finish`: a light line round every block is
  an outline, not stone. Then two large, faint patches of a warmer and a cooler stone (`paint` with `grain` 1, `opacity` 0.45). Bushes in eight to ten clumps,
  large in the middle and small round it, with bare rock between them, fine grass on the ledges, a few trails of ivy: one bush every
  few metres is a pattern.
- The landmark is as dark as its place says: with the sun behind it, its front is in shade, and only its edge is bright. Hundreds of small blocks make it
  colossal, a few large ones a toy; stains and moss in faint patches.
- Everything points to the landmark: the river in an S from the lower corner, the cloud banks (`cloud` SWEEP), a bridge, a fall straight below its gate. Give it
  one thing that is broken and does not fall, and something small beside it that tells how large it is: steps, a door, birds.
- The landmark is what the eye rests on, so it has to be a building and no cut-out. What took one from "a flat crescent" to the best thing in the picture:
  Draw it on a board of its own (`stand` with a `lens` four times as long, some hundred `form`s of `profile` FLAT, JOINed), then turn it 15 to 25 degrees about
  Z: its thickness shows along one side. Seen straight from the front the deepest carving is a drawing on a plate.
  Three depths at least: rims and piers that stand out, a channel of ribs and joints between them, recesses you could walk into; `nearer` and `thick` in steps.
  Three sizes: a few great bands, some twenty bays, hundreds of stones, a few of them slipped and one in fifty gone.
  A sun behind it leaves its front in one shade, so the stones' own tones have to part the planes: frames and ribs pale (`#eadccb`), walls grey, grounds of
  recesses a deep violet (`#665c72`); then `paint` `where` CAVITY dark and EDGE light, moss on UP, all faint. `light` with `glow` 0.25, or the sun eats the
  inner edge.
  A gate is cut right through and lies in a portal of three or four steps; water comes out over its sill and down a stair, broad on one side and narrow on the
  other.
  Where it breaks, the pieces that float off are cut from its own bands, ribs and all, each smaller and more turned than the one before; plain blocks are
  "pasted chips".
  One accent in the colour the sky has not: windows behind tracery, a star over the gate, GLOW with `throws`. Bare shining discs "look stuck on".
  Size is told by what one knows: six or eight broad trees 5 to 9 metres high on edges that show against the sky, spruces at its foot, a rail with posts, vines
  (`coat` LIP) with small leaves, `spare` the windows. Find the edge by going down a column of pixels until something is hit; a metre behind it a tree is
  hidden.
  Then give the mountains beside it more air (`paint` them half over with the sky's grey violet): a crisp snow peak next to it takes the eye.
- The sky is half of the picture, and what tells the hour. First `light` with `at`, then `sky` in slate and violet away from the sun with `sunward` rings round
  it. Then the clouds, all of them CUMULUS. First one great bank from an upper corner towards the landmark, `width` half of the picture's height and narrow at
  its end, `lump` 0.34, `much` 0.68. Then one or two cut off by the picture's upper edge, and three to five small flat ones that lead from the bank to the sun,
  10 to 30 pixels wide at 576 pixels' height, `lump` 0.6, `much` 0.7. WISP streaks looked scribbled there.
  Before a low sun that stands in the picture these steps went from 4.5 to 6.5 in blind reviews (released games had 8 to 9), for a picture of 1024 x 576 with
  the sun at [862, 120]:
  `{"do": "cloud", "kind": "CUMULUS", "path": [[-160, 40], [60, 56], [290, 92], [540, 168]], "width": [330, 320, 230, 60], "much": 0.68, "lump": 0.34, "crisp":
  0.75, "melt": 0.35, "seed": 29, "colour": "#ffce88", "shade": "#74749a"}`, and as a small one the same with `path` [[300, 236], [380, 233], [480, 237]],
  `width` [8, 20, 8], `lump` 0.6, `seed` 47.
  What reviewers named in the weaker ones: bright patches in the middle of the shade, lumps of one size all over (few broad forms, and crumbs only where the
  edge towards the sun breaks), cream in the place of gold, and a base that is nowhere.
- A figure before that sun: `light` with `bind` 0.85, `rim` 0.8 and `rim_width` 3, `side` so that she is seen 30 to 60 degrees off the sun's way and not
  straight against it or with it. Then one side of her hair is lit and one is not, with a clear border between them, and the gold along her edge reads as sun.
  Pale hair needs it most: as light in the shade as in the sun, it looked lit by another lamp than the valley.
- The river is carved last: first the hills on its banks, then a bed level with the ground (`land` with `to`), then deeper (`by` -5), then a narrow channel a
  little deeper still, or a rise in it dams the water. Its bed falls in steps, a wide shelf, a narrower one and the channel, so that it goes from pale to dark
  towards its middle; a bed of one depth is a green ribbon. Let it swell in its bends and narrow to half between them, or it is a ribbon.
  Water `clear` 1 to 1.5 where the river is two to five metres deep, so that its stones show at both sides and nothing in its middle, `deep` far darker than
  `colour`, `shore` 0.4, `surf` 0.3 or less, `flow` drawn along it. Then leave things out. A river is a small part of the picture: one broad band of colour, one
  stretch of light at its far end, two or three breaks of foam. Look at it at the size at which the picture is seen: if you find lines, sparks and stones there,
  it is gravel. So `ripples` 0.2 to 0.3, and give it width (`rise`) before you give it detail.
  Its colour is the hour's. A strong turquoise is a noon's: under a peach sky it looks painted on, and half that sky over blue green is mud. For an evening mute
  the water first (`colour` `#5e637a`, `deep` `#2d3448`; with `#4e8a97` and `#1e4966` the nearest bend is a turquoise that ends the evening in one step), then
  let it mirror (`mirror` 1.3, `ripples` 0.25, `sheen` 1): gold at its far end, rose with the trees upside down in the middle, slate near by. In blind reviews
  of one scene this was what helped; more sparks, streaks and a dozen boulders did not. Seen from higher up, where less is mirrored, it hangs on `deep`: pale or
  grey, it makes a dark cliff lighter in the water than it is, and the bend is fog; blue green, it ends the evening there. `colour` `#a5a090`, `deep` `#2b3a5c`,
  `clear` 2, `mirror` 1.55, `sheen` 1, `ripples` 0.18 went from rose over lilac to a dark slate blue without a break; with `ripples` 0.6 its glints were many
  and small, and reviewers saw noise. Stones, reeds and shrubs along both banks (copies set where the ground is just below and just above the water), or its
  edge is a cut in paper.
- Then its `bank`, in the picture's own view: gravel bars and earth, two or three metres wide. Colour it for the light: in a valley that the low sun does not
  reach, the shade halves it and turns it violet, so take it far paler and warmer than it should look (`#e8d3b0`, `#b58f66`). Let the grass end above it and
  hang over its upper edge.
  Three things made banks look poor in every review: glittering orange gravel ("foil", "dead leaves"), one width all along, and a bare patch with a smooth
  outline. So: matt brown earth, a dark wet edge at the water, pebbles only above it and in groups, `vary` 0.5 so that the meadow comes down to the water in
  places, and tufts of grass and sedge over whatever is still bare and smooth.
  Earth and stones that lie in the shade of a cliff turn navy blue, for the shade is violet: paint them a warm brown there (`#8a6a4c`), or a strip of the bank
  looks like cloth.
  Two or three groups of boulders in the current, of unequal size, half under water: foam breaks on them and drifts from them, and that is what makes it flow
  (more of them are litter); `rapids` right behind the two largest groups. The stones along it in three or four groups, one large among small, with nothing
  between them (a row of like ones is a kerb), reeds in clumps in the bends and behind stones. A bare strip, a string of
  pebbles or a row of reeds along all of it looks strewn by a machine.
- Meadows are not one green nor one length. First `paint` them in patches 40 to 100 pixels wide (`grain` 1): dry yellow, cool green, straw. Then short grass all
  over, and over it swaths of long pale grass (`coat` with `drifts` 1, `size` twice
  as large, `tips` straw, a tenth as many): no other step does as much against the look of felt. Give the ground `under` all over, or the border of the first
  `coat` shows as a line.
- The near edge, where grass ends at rock, is what the eye checks first. Look at it alone, three times as large, before the whole picture is drawn: one crumb of
  green on a front, one tooth in the line of the ground or one hole between two stones undoes it.
- What grows on a cliff stands on its shelves and at its foot, never on a wall. After each new cliff look where every plant has come to stand; a bush in the
  river or a tree on a wall is found by the first who looks. And no tall dark conifer before its foot: where the cliff stands on the ground has to be seen.
- Falls in two or three strands of unequal width, stones at the lip and at the foot of each. In one piece from top to bottom a fall is a strip of cloth. Let it
  land half way on a shelf of a few boulders, there with little spray, and leave that in four or five streams of unequal width that begin at uneven heights;
  below, wide `mist` over the water. For one that is one hewn thing, join copies of rock and shelf, draw the falls `on` that, and take it away again.
  Its water must come from somewhere one sees: down a stair, out of a gate, over the edge of a terrace, from between two stones. From under a plain beam it is a
  white patch. Its white is the haze's own colour made paler (`#f6e8da` with `deep` `#b09a94` in an evening's), never pure.
  A gate against a bright sky is cut right through (`merge` CUT with a solid longer than the wall is thick, and a little narrower than the frame): a dark panel
  is a hole nobody sees, the sky in it is the first thing the eye finds, and water over its sill has a source. Then `colour` and `deep` from warm at the sill to
  cool in the shade below.
  Look from the side at where the rock stands under the lip. A terrace that juts out thirty metres has nothing beneath it: set a wall right under its edge, and
  before that on both sides a tower of rock (HULL solids), the two of different height and width, so that the water comes down in a notch. The shelf it lands on
  is two solids at two heights with a boulder between them, or its edge is a ruled line.
  A far fall is a few pixels wide: draw it from the same `stand` with a `lens` four or five times as long, or it cannot follow a stair. Then look at it at the
  size of the picture, and try four seeds: one stream down the middle, or a broad and a narrow one; two alike are trouser legs, and `strands` 50 a curtain.
- Behind the last hill a flat sea to the horizon, or mist: the edge of the ground shows as a bright line. Where far mountains stand in that sea, their feet end
  in a line drawn with a ruler. Lay one more `mist` over them, dense and low, that begins only behind the landmark (`level` 0, `fade` 90, `half` 130, `patches`
  0.15, `size` 1500, `clear` 1000 for mountains at 2400), in the colour the sea has at the horizon.
- Woods in groups with clear ground between, tall in the middle and small at the edge, two or three hundred trees in all, not only firs: every third or fourth
  one a broad tree, and a few of those in autumn colours; the river stays in sight.
  How to make them is below. A light version of each (a tenth of the faces) for all that stand more than 130 to 200 metres off: what is too much to draw is left
  out, the smallest first.
  Tufts no higher than half a metre in the valley: larger ones make a model of it.
  At the figure's feet more and finer blades rather than larger ones, in drifts, with a few tall stalks and flowers of two colours; stiff thick blades steal the
  eye from the figure.
- A figure seen from behind that only stands says more than one that acts: a clear neck and calm arms. Turn it 25 to 35 degrees off your line of sight towards
  the landmark, so that one arm and the edge of the cheek show; the hips 7 centimetres over
  one foot and tipped by 9 degrees, the free foot 30 centimetres beside it and 10 forward. With 4 centimetres and the feet close together both reviewers still
  wrote "stiff", for under a wide coat only what the legs do below its hem is seen. A hand on a staff stands out to the side, past the hair, its elbow a little
  bent: before the hair no one sees that it holds anything. The free arm hangs, a little bent at the elbow, its hand a hand's breadth clear of the skirt,
  fingers loose: an open shape against plain ground. A raised hand needs a reason (it shades the eyes from a low sun) and nothing behind it: before a ruin
  or a wood it is a dark lump, reaching out it is a sleepwalker's, and with a star that floats over it a claw. A turned cuff ends at the wrist (a third shorter
  than from in front), or it swallows the hand.
- One wind for all of it, from what the figure looks at: `hang` the hair and its ribbons and `settle` the coat with the same `wind`, across the picture and a
  little towards you ([0.35, -0.03, -0.12] for hair, a third of that for cloth with `keep` 0.8; more, and the corners of the hem curl over into tubes). What
  brings a coat into the wind is `swept`, a quarter to a third of its length to the lee side and a tenth up:
  it then lies along the standing leg and streams on the other side, one line from the head to the hem. Without it a coat is an even bell, the body under it is
  lost, and the best stance reads as stiff.
- Feet stand in grass, not on it: 5 centimetres deep, the soles out of sight, a few blades like those of the hill (`coat`, 30 to 40 within a strip as wide as
  the foot) before each shoe and the foot of the staff. Shoes that show whole on top of the blades look like hooves. Legs seen against the dark side of a hill
  are pale from the knee to the heel, with dark seams: navy boots were two black sticks and the feet were gone.
  Then `tread`, `on` every kind of grass there and `by` the shoes, one shoe's width of `reach`, and once more, narrower, `by` the staff: the ring of blades that
  lean away and lie flat shows the shoe and gives her weight; without it she is put into the picture. The few blades that cross the shoes grow after that, half
  as long again as the rest, or they are pressed down with it. Heel and sole a pale tone too: dark ones are gone in the shade of the grass, and she stands on
  stumps.
- In the scene's shade colours that differ are not enough: lilac hair on a white dress became one blue mass, and everyone who saw it said so. What lies beside
  each other needs a lightness of its own, as seen in LIT at the size of the whole picture: hair light (`paint` it two shades paler, `finish` HAIR with a pale
  `shadow` like `#e8e3ff`), the dress under it a clear middle blue, the bodice dark, the boots pale again.
  Then the sun through what is thin: `finish` with `sheer` 0.05 for the hair and 0.03 for sash, tails and lining. Tips and the rim of the head glow warm, the
  middle stays cool; more than 0.08 and lilac hair is blonde. It needs the sun on the ground where she stands (`sunlit`),
  and so it is in a picture of her face alone: her hair has the light of her feet, whether they are in the picture or not.
- With the sun low in front, a figure's shadow falls towards you, and over the edge it stands at: let the light come from higher up and more from the side
  (`cast_height` 20, `cast_side` 8 to 15 degrees off the sun's), or it stands on nothing. Never lay a shadow by hand.
- One accent of colour that is in the costume or the sky too, in three to five places: blossom trees by the ruins, petals in the wind.
- Tones: half of the picture darker than a lightness of 55, the near third around 40, few strong colours, and the light ones warmer than the dark ones.

What makes it look poor: one green everywhere; even waves and rows; a straight path; a landmark as small as a tree; the same tree many times; blurred ground at
one's feet.

- Three depths that differ in value: near and dark with crisp detail, the middle ground lit, where the eye goes, the far one pale and bluish with hardly any
  detail.
- Mountains far off (`ridge`, each range its own skyline: long slopes, one main peak) are painted, not sculpted: SMOOTH their lumps away, then a `gradient` from
  pale blue-green at the foot to
  violet-blue on top; on each flank away from the sun one large `area` of a darker blue with a toothed edge along the ridge; snow as an `area` whose lower edge
  hangs in long teeth. All with `smooth` false.
- A broad tree is clumps of leaves at the ends of branches with sky between them, not one ball on a stick. Draw the wood first: a trunk that leans or bends,
  wide at its foot, and four to seven limbs that fork from it, taper and end inside a clump. Then ten to thirteen clumps of very unlike size
  in two or three storeys, a dome on top, a shelf to one side, a low arm to the other: from where one looks, two or three gaps with a limb across them. Clumps
  of one size are a heap of puffs, or grapes when they are pink.
  A clump is a BALL with a dozen others that stand out of it, every fourth of them large and the rest a third as big, longer than wide, each with the trunk's
  name as its `depth` and its own `nearer`; FUSE them (`cell` an eighth of the clump, `smooth` 3), then JOIN the clumps. `gradient` from a dark cool green at
  the bottom to an olive on top, then `paint` with `where` UP and DOWN.
- Its leaves are two things, drawn large with `poly`. Patches of seven that lie about cover it: 10,000 with `tilt` 0.2, `turn` 180, `vary` 0.2 (more is a
  speckle that hides the clumps), `sheer` a seventh of the tree's height and `under` true. Tufts, a twig with nine leaves on both sides and one at its tip, make
  its outline: 2,500, twice as large, `tilt` 0.5, `lift` a little below zero.
  Without the tufts its edge is moss, however good its light. Then JOIN wood, crown and leaves. For what stands more than 200 metres off (large ones: farther) a
  light version, a fifth of the leaves half as large again.
- A spruce or fir is one step, `fir`: a trunk that shows between boughs which hang and stand apart, the lowest the longest and down to the grass, dark within
  and light at the tips. Near ones each their own, in groups of three of unlike height; far ones closed, dark and a little cooler than the broad trees (`detail`
  does it by itself): light that comes through a small tree turns a wood into yellow fuzz.
  Before a shaded cliff the tips have to be lighter than the wall; and a low bush, tall grass or a stone at the foot of each, or it stands on the picture and
  not in the meadow.
- Bushes are the same clumps without wood, in masses that lean on one another and at the feet of trees. Give neighbours another colour or another kind, one
  yellow among the green, or a grove melts into one dark shape, and no spruces among broad trees. Three trees that stand clear, their limbs in sight, say more
  than nine in a heap. No tree in front of what the picture is about: look for those that hide a hand, an arch or the river, and make them half as high.
- Look at one tree by itself first, once with the sun behind it and once with it in front, `size` 1000. Its shade has to show clumps, light above and dark
  beneath; if it is one dark shape, the clumps are too alike or too close.
  Marked blind, trees made so are still a step short of a studio's (6 to 7 where those get 7.5 to 9). The one thing named every time: with the sun right behind
  it a crown is a dark middle in a bright edge. Where the composition allows, let the sun come from one side, so that whole clumps are light and others dark.
- A river seen from above: a white hem of foam along both its shores is what makes it a painted strip. Foam belongs to stones and to short pieces of the shore;
  everywhere else water ends where the bed comes up through it.

## painting
- Flat colours first, for the whole thing, and judge them together (`look` mode FLAT). Few hues: one leads, one supports, one small accent.
  Skin and light colours warm; shadows shift to violet or blue, never to grey.
- Paler than one dares: skin of the same heads has a saturation of 0.05 to 0.10 at a value of 0.95 to 0.98 (`#fdeee7`, not a tan of 0.2), its shade on the neck
  is a rose, and white cloth is white (`#fbf9f7`): cream beside a pale face looks old and dirty.
- Then a `gradient` over each part, a tenth to a fifth lighter where it should be seen (face, chest) and darker and cooler at its ends (feet, hair roots, hem).
- Then form: `paint` MULTIPLY with `where` CAVITY in a cool mid tone, `where` EDGE with SCREEN in a light warm one, both under 0.4 `opacity`.
- Then lines and patterns by hand: seams, folds, a hair sheen as a broken band. Hard edges (`hardness` 1) for shapes, soft ones for blush.
- Paint each side from a view that faces it. What you see at a slant smears when seen from elsewhere: `facing: 60` keeps a stroke or an area to what is turned
  to
  you, and the next view, 60 degrees on, does the rest; take the same colours with `{"at": [x, y]}`. A band right round a form: the same height painted from
  front, right, back and left, or `through` true from the front where front and back are alike.
- `grain` 0.2 to 0.4 on stone, wood and ground takes the plastic look off. None on skin and metal.

## finishing
- `finish` each thing by its material, then `light`, then look in LIT: this is where flat colours become a game's picture. TOON is only a way of looking: the
  file has plain materials until `finish`, or the
  plain step `toon`, gives things their bands of light and their outline.
- Large things and many small ones take their time: JOIN the stones of a wall or the locks of hair first, and `finish` them once.
- Fewer things: JOIN all locks to one, a garment with its trims to one, left and right to one. A character is five to ten things, not sixty.
- Lines are thin: about a thousandth of the figure's height (`width` under a pixel where she fills the picture), and never black: a brown rose on skin, a deep
  tone of its own on hair. Twice as thick, and the same figure is a sticker.
- `light` stands where it was put: a picture of the back is lit from the front unless you give `light` again in that view.
- A fused or sculpted form has far more faces than a game wants. When its shape is right, `surface` QUADS for what bends (a head 3,000 to 6,000 faces, a body
  6,000 to
  12,000, a tail 1,500) and REDUCE for what does not (a rock 200 to 800, a lantern 1,500 to 3,000); the paint stays. Look again: thin tips and creases suffer
  first.
- Paint fine things after that, not before: a new mesh takes the old paint from a picture of the same size, and each time a little sharpness goes.

## film
- Finish the still picture first: a film shows every fault of it for seconds, and from sides that no picture showed. What the camera passes has to be finished
  all round.
- Draw one picture for each second of the way at the size of the film, and look at every one before the long drawing. What was made to be seen from one height
  shows its faults from another: a far mountain whose foot is cut off at the horizon floats over the sea once the eye is low (let its foot reach under the
  water), stones that lie just under the water shine through it as pale ghosts, a petal of five corners flies past close by.
- Then what moves: `wind` (one breeze, `much` 0.4 to 0.6), `sway` for grass, trees, vines, a few birds and petals, `sky` with `drifts` true, so that its clouds
  go too; for a figure `idle`, then `sway` HAIR and CLOTH.
- The way, keys of `[second, place]`: begin close (a face, `lens` 40 to 50, a metre away, `focus` on her so that what is behind is soft), go round, let the land
  open behind her, pass low and near to things (grass, a branch, stones), end on the landmark, wide and higher. Near things that pass by give the speed; from
  high up nothing seems to move.
- A face that fills the picture wants thin lines: `finish` with `width` 1 on all she is and wears, in the nearest view of the film. Lines made for a whole
  figure are four pixels wide there, and her hair has teeth along them.
- One move, not five: every key goes on in the direction of the one before. 2 to 4 seconds between keys; 5 to 10 metres a second over land, a tenth of a turn a
  second round a person. A key that turns back jerks however smooth the line is.
- Look at the way before you draw it: 12 pictures along it (`size` [480, 270], `fps` 0.3 or so of the real one, a folder of its own), see where it goes through
  a tree, under the ground, past bare ground, and mend the scene or the way. Then a small one of all of it (`size` [640, 360], `fps` 12), and watch it run:
  flicker, popping and jerks show in no still. When it is drawn, measure each picture against the next, part by part: light or sharpness that changes at once
  and comes back after a picture or two is a fault, and easily taken for a blink.
- Whoever stands there blinks each 2 to 6 seconds and when the head turns, and looks at something: at the viewer first, then where the camera goes next. The
  head turns 20 to 30 degrees, in two to three seconds.
- Hair and cloth move a hand's breadth, not an arm's: a scene with a breeze is calm. Its loose ends go farthest and latest.

## judging
- Shrink it: `look` at `size` 192. Can you tell what it is, and where to look first?
- SILHOUETTE from four sides: interesting and readable without the inside?
- CLAY with `light` from the side: lumps, dents, faceting?
- FLAT: do light, middle and dark make three clear groups?
- Is it better than before? Keep the last picture and lay both side by side. Ask someone who has not made it which one is better, part by part (pose, arms,
  hair, face, lines), and ask twice with the
  order turned round: where a picture lies decides more than what it shows (of two, one above the other, 13 of 14 chose the lower; side by side 14 of 18 the
  left one, and then 7 of 8 the right one), so only what holds in both orders counts. Say before you ask how many must agree, 7 of 8 for instance, and keep to
  it. The worst fault of each, which they name in both orders alike, tells you more than which one they chose. That tells more than a mark out of ten, which
  differs by a whole one between two judges of
  one picture. Keep what won, and put back what was better before.
  One figure to a judge, with a mark for each part of a fixed list, does away with that habit, but such marks hardly move: 22 of 28 marks for the arms of three
  versions were a 5. They tell a fault that all name, not a small step forward. A studio's own figure, shown in the same scene and light, got 5.2 of 10 from
  four such judges, a figure made here 5.5 from fourteen: marks of that kind cannot tell the two apart.
  Give the judge both pictures drawn alike and as the viewer will get them: the same size, the same smoothing, the same moment. A quick picture with jagged
  edges loses to a fine one whatever is on it. And delete the old picture before you draw the new one: where a drawing fails, the old file is judged in its
  place.
- What is new is not better because it took long. Twice a rebuilt cliff lost to the one it was to replace, though it kept every rule above; the old one with its
  three worst faults mended then won. So mend what is named before you build anew, and keep the old one until the new one has won.
- Then `agent.health.report`, `agent_render` with real light, and `agent.contact` for things that float. Say plainly what is still not right.
