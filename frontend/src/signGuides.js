// Animated guides for the featured everyday signs. Files live in public/assets/signs/:
//   anim/<gloss>.mp4  looping animation (scripts/make_sign_animations.py)
//   <gloss>.jpg|svg   optional 3-step picture strip (scripts/make_sign_guides.py)
// Signs marked inBaseModel are in the INCLUDE dataset: their animation is the real INCLUDE video (CC-BY-4.0,
// Sridhar et al. 2020) and the INCLUDE model already knows them. The others are illustrations; record them on
// Teach signs to make them recognisable. ISL varies by region: any version works if you sign it consistently.
const anim = (g) => `/assets/signs/anim/${g.toLowerCase()}.mp4`;

export const SIGN_GROUPS = [
  { id: "simple", title: "Very simple — one movement" },
  { id: "greet", title: "Greetings" },
  { id: "question", title: "Questions" },
];

export const FEATURED_SIGNS = [
  // ---------------------------------------------------------------- very simple
  { gloss: "YES", title: "Yes", group: "simple", steps: [
    "Make a fist at chest height.",
    "Bend the wrist down and up twice, like a nodding head (nod your head too).",
  ] },
  { gloss: "NO", title: "No", group: "simple", steps: [
    "Raise your index finger at shoulder height.",
    "Wag it side to side 2–3 times while shaking your head slightly.",
  ] },
  { gloss: "GOOD", title: "Good (thumbs up)", group: "simple", steps: [
    "Make a thumbs-up at chest height.",
    "Push it a little forward and up, then hold it for a moment.",
  ] },
  { gloss: "BYE", title: "Bye", group: "simple", steps: [
    "Raise your open hand beside your head, palm facing forward.",
    "Wave it side to side three times.",
  ] },
  { gloss: "STOP", title: "Stop", group: "simple", steps: [
    "Hold a flat hand in front of your chest, palm facing out.",
    "Push it firmly forward and hold.",
  ] },
  { gloss: "WATER", title: "Water", group: "simple", steps: [
    "Curve your hand into a C, as if holding a glass.",
    "Lift it to your mouth and tilt it, like drinking. Do it twice.",
  ] },
  { gloss: "SORRY", title: "Sorry", group: "simple", steps: [
    "Make a fist and place it on the middle of your chest.",
    "Move it in small circles twice, with a sorry face.",
  ] },
  { gloss: "THANK_YOU", title: "Thank you", group: "simple", inBaseModel: true, steps: [
    "Bring both open hands to your lips, fingers up.",
    "Move them forward and down toward the person.",
  ] },
  // ---------------------------------------------------------------- greetings
  { gloss: "HELLO", title: "Hello", group: "greet", inBaseModel: true, image: "/assets/signs/hello.jpg", steps: [
    "Raise your right open hand to your forehead, like a salute.",
    "Move the hand forward and out, away from your head.",
    "Finish with the open palm facing forward at head height (a small wave).",
  ] },
  { gloss: "NAMASTE", title: "Namaste", group: "greet", image: "/assets/signs/namaste.svg", steps: [
    "Bring both open hands up in front of your chest.",
    "Press the palms together, fingers pointing up, at chest height.",
    "Hold for a moment with a small nod or bow.",
  ] },
  { gloss: "GOOD_MORNING", title: "Good morning", group: "greet", inBaseModel: true, steps: [
    "Start with your hand in a fist at chest height.",
    "Raise it beside your head with the thumb and index finger making a circle and the other fingers open — like the sun rising.",
  ] },
  { gloss: "GOOD_NIGHT", title: "Good night", group: "greet", inBaseModel: true, steps: [
    "Raise an open hand beside your face.",
    "Close the fingers onto the thumb (like eyes closing), open, and close again.",
  ] },
  // ---------------------------------------------------------------- questions
  { gloss: "HOW_ARE_YOU", title: "How are you?", group: "question", inBaseModel: true, image: "/assets/signs/how_are_you.jpg", steps: [
    "Point your index finger at the person (YOU).",
    "Both hands in front of the chest, fingers loose, turn them over once.",
    "Raise both hands to shoulder height in an 'OK' shape (thumb and index touching) and shake slightly.",
  ] },
  { gloss: "WHAT_ARE_YOU_DOING", title: "What are you doing?", group: "question", image: "/assets/signs/what_are_you_doing.svg", steps: [
    "Point your index finger at the person (YOU).",
    "Make two fists and tap the right fist on the left fist twice (DO).",
    "Open both hands palms up at waist height and shake them side to side, eyebrows raised (WHAT?).",
  ] },
].map((s) => ({
  inBaseModel: false,
  ...s,
  video: anim(s.gloss),
  source: s.inBaseModel ? "Real video from the INCLUDE dataset (CC-BY-4.0)" : "Animated illustration",
}));

export const featuredByGloss = Object.fromEntries(FEATURED_SIGNS.map((s) => [s.gloss, s]));
