# VeloCV Real-Footage Capture Protocol

A complete, in-depth walkthrough for recording the checkerboard calibration
video and the real object-motion clip(s) used to validate VeloCV against
genuine physics (fitted gravity vs. 9.81 m/s²), not just synthetic test data.

This assumes: one phone, one printed checkerboard (already done — see below),
a ball or similar object, a credit card or coin, and somewhere to prop the
phone up.

---

## 0. Why each piece exists (context, not busywork)

- **Checkerboard video** → solves for your camera's focal length and lens
  distortion (a property of the camera/lens itself).
- **Object-size reference photo** → solves for the tracked object's real
  physical size (a property of the object, unrelated to the camera).
- **The motion clip itself** → the actual data the pipeline analyzes.

These are three independent pieces of information. Getting any one of them
wrong doesn't invalidate the others — but all three feed into the final
accuracy, so it's worth doing each one carefully.

---

## 1. Equipment checklist

- [ ] Phone with a normal video mode (NOT slow-motion — see §4 for why)
- [ ] The printed checkerboard (confirmed 2cm/20mm squares — done)
- [ ] Something rigid to mount the checkerboard on (clipboard, book, tape to
      a wall) so it stays flat, not floppy
- [ ] A ball or similar object to track — bigger is better (see §6)
- [ ] A credit card or coin, for the object-size reference photo
- [ ] Something to prop the phone against so it stays still (a stack of
      books, a shelf, a tripod if you have one — anything that isn't your
      hands)

---

## 2. Pick one fixed camera position — used for everything below

Before recording anything, decide where the phone will sit and don't move it
again until you're completely done with both the checkerboard video AND the
motion clip. This matters because the checkerboard calibration is only valid
for the exact zoom/framing/position it was recorded at — moving the phone
even slightly between the two recordings invalidates the calibration for the
real clip.

Practical setup:
- Prop the phone up so the camera is roughly waist-to-chest height, pointed
  at an open area (a hallway, a room corner, outdoors against a plain wall)
  where you'll later drop/toss the object.
- Leave enough open space in frame for the object to fall/arc through
  several feet of motion without leaving the frame.
- Do not touch zoom, and do not pick the phone up again until both
  recordings are done.

---

## 3. Use the main camera at 1x zoom — no exceptions

Use the phone's default main (wide) camera lens at **exactly 1x** — no
digital zoom, no switching to an ultra-wide or telephoto lens, for either
recording. Modern phones have multiple physical lenses plus digital zoom in
between them; each is a genuinely different camera with its own focal
length and distortion. Locking to 1x removes an entire axis of ambiguity
between the checkerboard video and the real capture — as long as neither
recording ever zooms or switches lenses, they're guaranteed to be using the
same physical camera.

Also keep the **same resolution and video-quality setting** (e.g. 1080p at
30fps, whatever you pick) for both recordings. Some phones apply a
different sensor crop at different resolutions even at "1x" zoom, which
would silently reintroduce the same mismatch this section is trying to
avoid.

## 4. Set the phone to normal video mode — not slow-motion

This is one of the most important — and least obvious — instructions in this
whole protocol. Phone slow-motion modes often **lie about their own frame
rate**: a 240fps slow-mo recording frequently gets *saved* as a file that
reports 30fps, because the phone stretches the playback speed automatically.
If we don't know the true capture rate, every speed number the pipeline
computes comes out wrong by a predictable but avoidable amount.

Normal-speed video mode doesn't have this problem — the frame rate the file
reports is the real one. Use normal mode for both the checkerboard video and
the motion clip.

(If you specifically want to try slow-motion later for a smoother-looking
capture of a fast toss, that's a valid thing to experiment with — just flag
it clearly when you send the file, and we'll need to determine the true fps
some other way rather than trusting the file's metadata.)

---

## 5. Film the checkerboard calibration video

1. Stand in front of the fixed phone position with the printed checkerboard.
2. Start recording.
3. Hold the checkerboard so the **entire board is visible** in frame, and
   move it slowly through a variety of:
   - **Positions** — center, left side, right side, top, bottom, corners of
     the frame
   - **Distances** — closer to the camera, farther away
   - **Tilts and angles** — angled left, angled right, tilted toward/away
     from the camera

   Do NOT hold it perfectly flat/perpendicular to the camera the whole
   time — that's actually the *worst* case for this kind of calibration.
   The math needs to see the board from varied angles to properly solve for
   focal length and distortion. Think of it as "wave it around naturally
   through a bunch of different poses," not "hold it steady."

4. Record for about 20-30 seconds total. Minor blur on a few frames is
   fine — plenty of frames will still be clear enough to use.
5. Stop recording. Don't move the phone.

**Common mistakes to avoid:**
- Letting part of the board go off-screen (keep all of it in frame at all
  times)
- Holding it at just one distance/angle the whole time (defeats the purpose)
- Glare/reflection washing out the black/white squares — avoid pointing it
  directly at a bright light source or window

---

## 6. Film the object motion clip

1. Without moving the phone, remove the checkerboard.
2. Position yourself so the object's flight path will be **side-on** to the
   camera (moving left-right or up-down across the frame, not straight
   toward or away from the camera). Side-on motion is significantly more
   accurate for this system — motion toward/away from the camera is a
   harder, noisier case.
3. **Object size matters more than you'd expect.** In earlier testing, a
   small ~2cm ball came out as only ~8 pixels across in the video — far
   below the accuracy threshold this tool needs (it wants at least ~25
   pixels across), which made the results noticeably worse. Use something
   fist-sized or larger if you can (a tennis ball, a bit larger even is
   fine) rather than something marble-sized. If you must use something
   small, get the camera closer to the action.
4. Options for the motion itself (pick one or do a few):
   - **Drop**: hold the object up, let go, let it fall straight down.
   - **Toss up**: toss it gently straight up and let it fall back.
   - **Arc toss**: gentle underhand toss across the frame, left-to-right or
     right-to-left.
5. Start recording *before* you release the object (so the release moment
   itself is captured), and keep recording until it lands/leaves frame.
   A few seconds is plenty per take.
6. Feel free to do 2-3 takes — more data is better, and it's low-cost to
   grab a couple of variations while you're set up.
7. Stop recording.

**Common mistakes to avoid:**
- Handheld/shaky phone during this recording (it must stay just as still as
  during the checkerboard video)
- Motion that goes mostly toward/away from the camera instead of side-on
- Cluttered, high-contrast, or moving background (a plain wall or empty
  hallway works much better than a busy room)

---

## 7. Get the object's real-world size

Separately from all of the above — take one more photo (a still photo is
fine, doesn't need to be video):

1. Place the object next to a credit card or coin, both **flat and in the
   same plane** (same distance from the camera, both lying on a table or
   held at the same depth) — not one in front of the other.
2. Fill a reasonable portion of the frame with both objects (don't take the
   photo from across the room).
3. Make sure both the object and the reference item are in sharp focus and
   well-lit, with a clear edge/boundary visible on each.

This lets the exact real-world size of your object be computed from the
card/coin's known, standardized dimensions — no ruler-reading required.

---

## 8. What to send over

Once everything's recorded:
- The checkerboard video file
- The motion clip(s) (1 or more takes)
- The object-size reference photo
- A quick note on which take is which, and confirmation that all of this
  was recorded in normal (not slow-motion) video mode

From there: camera calibration, object-size calibration, and the actual
validation runs happen automatically — you shouldn't need to do anything
else manual after this point.

---

## 9. Frequently anticipated questions

**Does the checkerboard need to stay in one spot, just tilting in place?**
No — moving it around the frame (not just tilting in place) is exactly
what's wanted. Both position and angle should vary.

**Does the phone need to be perfectly level/perpendicular to a wall?**
No such requirement. It just needs to stay physically still between the two
recordings.

**Can I use a different object than a ball?**
Yes — any object works, provided it's reasonably rigid (doesn't change
shape mid-flight) and is large enough to be tracked reliably (see §6).

**What if I can't get a clean side-on shot?**
A shot with some toward/away motion still works, just with reduced accuracy
on that axis — better than nothing, and worth flagging when you send it so
the results are interpreted correctly.

**What if my object leaves the frame partway through?**
That's fine as long as there's a reasonable stretch of continuous, visible
flight — a partial capture still gives usable data.

**Do I need special lighting?**
Just avoid strong backlighting (object as a dark silhouette) and avoid
glare/reflection directly on the checkerboard. Normal indoor or daylight
lighting is fine.

**Why does every camera need its own checkerboard calibration — can't the
code just know a phone's specs from its model name?**
Different phones (and even different lenses on the same phone) have
different focal lengths, sensor sizes, and lens distortion — there's no
single constant that works for every camera. A phone-model lookup table is
a plausible future improvement, but real video-mode field of view often
differs from a phone's published specs (different sensor crop depending on
resolution/mode), so it would only ever be a better guess, not a real
calibration. The checkerboard solves for the *actual* camera in your hand,
every time.

**How much does skipping the checkerboard (the "estimated" tier) actually
cost in accuracy?**
It's asymmetric across axes, confirmed by direct derivation against the
actual code: **lateral position (left-right, up-down in frame) is exactly
unaffected** by a wrong focal-length guess, whenever the object's real size
is known — the error cancels out algebraically. **Depth (distance toward/
away from the camera) is not protected the same way** — it scales in direct
proportion to how wrong the focal-length guess is (a 2x focal-length error
produces a 2x depth error). Since gravity acts along the vertical axis, a
mostly-vertical throw or drop is barely affected by estimated-tier error at
all; motion with a real toward/away-from-camera component takes the full
brunt of it, compounding with that axis's already-weaker general accuracy
(see the design spec's error budget). Separately, "estimated" tier also
assumes zero lens distortion and an exactly-centered optical axis, both of
which matter more the closer the object gets to the frame's edges. The
checkerboard removes all of these at once.
