# PPE Vision | Four-minute live demo

## Before the audience arrives

Follow the [installation guide](../../README.md) and start the app with the repository launcher. Plug in the laptop, close camera apps and open [the slides](../report/PPE_Vision_Presentation.pptx). Start the app
and run the photo once to warm up both models. Keep [the narrated demo](PPE%20Vision.mp4) open
as a fallback. Use the laptop camera only with consenting participants.
Keep recording off. Local inspection logs can still contain evidence.

## 0:00 to 0:30 | Ask a question

“Which worker would you check first? PPE Vision looks for a helmet and a
vest on each person. When someone is partly hidden, the supervisor needs
to see why a decision was uncertain.”

## 0:30 to 1:30 | Check a photo

Choose **Image**, **Detail**, automatic violation detection on, confidence
0.25. Upload [US-01.jpg](Photos/US-01.jpg) and press **Analyze image**.
Open **Source comparison** and **Worker evidence**.

Our run found seven workers. Two had both items matched, four needed
review and one was flagged. Zoom in on the leftmost worker. A hard hat
is visible even though the model missed it. Explain why a supervisor
should inspect the source before acting.

## 1:30 to 2:30 | Follow an alert

Select **Video**, **Balanced**, **Analyze every frame**, Original resolution
and frame limit 0. Upload [03-Worst.mp4](Clips/03-Worst.mp4) and press
**Analyze video**. While it runs, explain how sparks obscure the worker.

Our run analyzed 64 frames. Show the two helmet alerts at 2.0 and 4.5
seconds. Both have track T001. These are separate episodes on one track.
A track is temporary and cannot establish a person's identity.

Other examples include [the open roof](Clips/01-Best.mp4) and
[the crowded briefing](Clips/02-Average.mp4). The names describe visibility.
They do not rank accuracy or site safety. Each file is eight seconds long
at 8 fps. This is independent of how fast the CPU analyzes it.

## 2:30 to 3:30 | Show the webcam

Choose **Live camera**, **Balanced**, **In this browser** and **Laptop / USB
camera**. Press **Start live camera**. Stand back so your head and torso
are visible. If available, put on a vest or helmet in the classroom.
Press **Stop live preview** and wait for the summary. Leave any protective
equipment in place on a real job site.

Explain that the preview can move faster than inference. On the test
laptop, two mixed-scene runs measured 3.69 and 4.43 analyzed frames per
second after startup. More people in view can slow processing.

## 3:30 to 4:00 | Hand over the evidence

Click **Download CSV** and **Download Excel**. Show the workbook totals
and detail rows. Photos have one row per worker. Video and live CSVs
list flagged episodes. With no episodes a header-only CSV is expected.
Use the stairwell example to show populated rows. JSON preserves the
underlying evidence for further inspection.

“We can flag a moment, explain the decision and give a supervisor the
original evidence to review.”

## What changed

- The inspection summary now separates photo counts from video tracks,
  repeated observations and flagged episodes.
- CSV and Excel exports complement the existing JSON evidence.
- The live pipeline skips pose work on empty frames and handles delayed
  results. The existing detector still evaluates person frames.
- The project includes a narrated walkthrough and repeatable field examples.

## Media credits

Ray Flores, U.S. Department of Labor. Public domain footage via DVIDS.
Original source times in seconds, trimmed and resampled for this demo.

01  Construction B-Roll, 37.0 to 45.0
https://www.dvidshub.net/video/529089/construction-b-roll
02  Meeting, Stretching and Preparing, 39.3 to 47.3
https://www.dvidshub.net/video/529097/construction-b-roll-meeting-stretching-and-preparing
03  Grinding, 17.6 to 25.6
https://www.dvidshub.net/video/529090/construction-b-roll-grinding
https://www.dvidshub.net/about/copyright

The appearance of U.S. Department of War (DoW) visual information does
not imply or constitute DoW endorsement.

US-01 is a still from the briefing at 42 seconds. The film also features the public domain Satpara Irrigation Project photograph by USAID Pakistan. Narration uses Kokoro af_heart. The film has embedded visual captions and a separate English SRT for editing.
