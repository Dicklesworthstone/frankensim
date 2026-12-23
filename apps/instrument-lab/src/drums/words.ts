// The page's own account of the model. Claims here are the ones the notes file supports.
/** What an unfinished page still lacks, in its own words. */
export const early=(missing:string[],playable:boolean)=>`<p><strong>This page is an early version.</strong> ${
  missing.length?`Still being solved: ${missing.join("; ")}. `:""}${playable?"":"Playing the drums live is still being prepared."}</p>`;
export const methodText=`
<p>Every sound here is solved. Each drum and cymbal starts at rest, a stick or finger arrives at a stated speed, and the surfaces, the trapped air and the wires do the rest. Nothing is sampled, filtered or tuned by ear.</p>
<h4>What is solved</h4>
<p>Drumheads are stretched films with bending stiffness, internal loss and the load of the air they move. Cymbals are thin curved bronze shells that bend far enough to change their own stiffness, which is where the wash of a crash comes from. The two heads of a drum push on the same air. The snare’s twenty wires are steel coils that lift off the lower head and land again. The hi-hat is two shells that meet at the rim under a foot’s pull.</p>
<p>Each piece is a solution of its own. All are heard at the same pairs of points in the room, one for each ear, and the pressures there are added. One gain serves a whole performance at each listening place. The drums do not excite one another. The floor reflects the drums; there are no walls.</p>
<h4>What the player does</h4>
<p>The notes and their times were read from recordings. The speeds, the places and the hands follow from a declared player: stick speeds lie in the range measured for a professional drummer, and the other numbers are stated estimates. The person in the picture is drawn to hold the sticks where the solution and the score put them. No muscle or bone enters the sound.</p>
<h4>What the picture shows</h4>
<p>Surfaces move with the solved displacement, enlarged by the factor beside the view. Colour is their velocity. During a stroke, and for 15 thousandths of a second after it begins, the tip stands where the solver puts it; the path between two strokes is drawn. Slow motion is silent.</p>
<p><a href="https://github.com/Dicklesworthstone/frankensim/blob/main/data/instruments/phrases/drums.md" target="_blank" rel="noreferrer">Construction, readings and limits ↗</a></p>`;
