// The page's own account of the model. Claims here are the ones the notes file supports.
/** What an unfinished page still lacks, in its own words. */
export const early=(missing:string[],playable:boolean)=>`<p><strong>This page is an early version.</strong> ${
  missing.length?`Still being solved: ${missing.join("; ")}. `:""}${playable?"":"Playing the drums live is still being prepared."}</p>`;
export const methodText=`
<p>Every sound here is solved. Each drum and cymbal starts at rest, a stick or finger arrives at a stated speed, and the surfaces, the trapped air and the wires do the rest. Nothing is sampled, filtered or tuned by ear.</p>
<h4>What is solved</h4>
<p>Drumheads are stretched films with bending stiffness, internal loss and the load of the air they move. Cymbals are thin curved bronze shells that bend far enough to change their own stiffness, which is where the wash of a crash comes from. The two heads of a drum push on the same air. The snare’s twenty wires are steel coils that lift off the lower head and land again. The hi-hat is two shells that meet at the rim under a foot’s pull.</p>
<p>Each piece is a solution of its own. All are heard at the same pairs of points in the room, one for each ear, and the pressures there are added. One gain serves a whole performance at each listening place. The bass drum and the tom sound on both heads of the snare drum, and its wires answer. No other drum excites another.</p>
<h4>The room</h4>
<p>All the drums are heard in the studio the picture shows, 8.4 by 6.6 metres and 3.5 metres high. Two of its walls have heavy cloth behind the wooden slats, two have plywood; the ceiling is hung with sound-absorbing tiles and a rug lies on the planks. Each wall sends back the pressure the drum itself sent towards it, less what a wall of that kind was measured to absorb. “No room” in the listening places takes the walls and the ceiling away. In the shuffle and in Bach each drum is one body standing free in the air: low notes pass round its shell. The two heads of a kit drum add or cancel at the listener.</p>
<h4>Checked against a real drum</h4>
<p>The two kettledrums are described from one measured orchestral drum. The same drum was also timed: tuned to A, its lowest tone took 3.0 seconds to fall by 60 decibels, and tuned to D only 1.0, because a higher note leaves the skin faster. The solved drum takes 2.1 and 0.8 seconds. Neither time was put in.</p>
<h4>What the player does</h4>
<p>The notes and their times were read from recordings. The speeds, the places and the hands follow from a declared player: stick speeds lie in the range measured for a professional drummer, and the other numbers are stated estimates. The person in the picture is drawn to hold the sticks where the solution and the score put them. In the three scored performances no muscle or bone enters the sound.</p>
<h4>What the picture shows</h4>
<p>Surfaces move with the solved displacement, enlarged by the factor beside the view. Colour is their velocity, on the scale beside the view. While the music plays, a strong colour fades over about a twentieth of a second, so that the drums do not flash. A stopped picture shows its own moment alone. During a stroke, and for 15 thousandths of a second after it begins, the tip stands where the solver puts it; the path between two strokes is drawn. Slow motion is silent.</p>
<p><a href="https://github.com/Dicklesworthstone/frankensim/blob/main/data/instruments/phrases/drums.md" target="_blank" rel="noreferrer">Construction, readings and limits ↗</a></p>`;
