import SignGuide from "../components/SignGuide.jsx";

export default function Signs() {
  return (
    <>
      <div className="page-head"><h1>Sign guide</h1><p className="muted">Every sign the app uses, with a looping animation and step-by-step instructions.</p></div>
      <section className="card">
        <p>How to perform everyday signs — each one plays as a loop. Signs marked <span className="badge">works now</span> are already known by the INCLUDE model. To make the others recognisable for you:</p>
        <ol>
          <li>Open <a href="#/teach">Teach signs</a>, pick a sign from the quick-pick buttons and record it 10–15 times.</li>
          <li>Do the same for every sign you want (at least 2). Perform each one the same way every time.</li>
          <li>Press <b>Train</b> (Pose Transformer gives the best accuracy), then open <a href="#/live">Live camera</a>.</li>
        </ol>
        <p className="note">Indian Sign Language varies by region. If you know a different version of a sign, use it —
          the model learns whatever you record, as long as you do it consistently. Signs are shown facing you, as if you
          were looking at the signer.</p>
      </section>
      <SignGuide />
    </>
  );
}
