# Labelling rules

One page, used for every label check. Examples: `python analysis/label_check.py sample` draws them into
`data_label_check/examples.jpg`; the review tool shows them under "Rules".

**General**
* One object, one box. A second box on the same object is a duplicate.
* Judge only what the photo shows. If you cannot see it, answer "Cannot tell".
* Small things: a missing box counts only for people taller than about a tenth of the photo, and for hats and vests on such people.

**Person**
* The box holds the visible body from the top of the head or hat to the feet, or to where the body is hidden or the photo ends.
* The box does not fit when it cuts off a visible head or visible legs, or is clearly much too big (about a third or more).
* A little too wide or too narrow around arms or held tools is fine, and so are people hidden by things or cut by the photo.

**Hard hat**
* A construction or industrial hard hat, also one with a chin strap. A chin strap alone does not make it one.
* Not a hard hat: army, cycle, motorcycle, sports and firefighter helmets, caps, hoods, scarves (decision D84).
* A hard hat held in the hand or lying around is still a hard hat. (Whether a worker *wears* it is a different question.)

**Safety vest**
* Only a sleeveless high-visibility vest, also when worn over other clothes.
* A high-visibility jacket, shirt or overall is not a vest, even with reflective strips. It keeps its own answer, "Jacket, not a vest", so the kind is not lost.
* **Hi-vis jacket** (also shirts, overalls and bodysuits with sleeves): the cloth is neon yellow, neon orange, neon red or neon green **and** it has reflective strips. Both are needed.
* A uniform, overall or bodysuit without strips is not hi-vis, even if it is red, orange or yellow. A dark or blue uniform with strips is not hi-vis either. It gets no label.
* A belt or a sash is not a vest.
* The 195 "don't know" areas in SH17 (hi-vis overalls) stay as they are. The 31 hand-checked photos still hold some jackets labelled as vests; they belong in version 2 of the corrected evaluation.

**What the sample decides** (settled before any answer was read)
* Results are read after round 4 and round 10 only, per dataset, from the 95% range of the share of wrong boxes. Lower end 5% or more: investigate and clean what is wrong. Upper end 10% or less: lower priority. Otherwise: unresolved.
* A missing box is counted per photo, never as a share of workers. The same 5% lower end is the warning sign.
* This sets priorities. It does not certify a dataset. A clear mistake may always be fixed in a new version.

**Fixing a label**
* Clearly wrong: remove it. Unclear: "don't know", so it teaches nothing either way.
* Originals stay as they are. Changes go into a new version, listed one by one with the reason.
