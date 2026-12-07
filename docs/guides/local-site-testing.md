# Testing on local (Pakistani) construction sites

Public PPE datasets are mostly clean, sharp, well-lit photos from abroad. Local
sites look different: low-cost DVR/CCTV cameras, phone videos forwarded on
WhatsApp, dust, harsh midday sun, dim covered areas, crowded scaffolding, and
workers in shalwar kameez, caps, topis, turbans or cloth head-wraps that are not
helmets. This page explains the three ways the project now tests for that.

| Tool | What it answers | Needs |
| --- | --- | --- |
| `scripts/site_conditions_benchmark.py` | How much does accuracy drop under CCTV, WhatsApp, dust, sun, low light, blur, night? | Only the existing dataset (simulated conditions) |
| `scripts/field_test.py` | How accurate is the system on **our own** site photos/videos? | Your footage + a person filling yes/no answers |
| `ppe webcam --url ...` | Does it work live on a phone camera or site CCTV/DVR? | A phone or DVR on the same Wi-Fi/network |

![Simulated site conditions](../assets/site-conditions-examples.jpg)

## 1. Simulated site conditions (no new data needed)

```bash
python scripts/site_conditions_benchmark.py --weights models/best.pt --output outputs/site-conditions \
    --violations --limit 60
```

Creates degraded copies of the validation images (low-cost CCTV, WhatsApp forward,
dust haze, harsh sun, low light, motion blur, night CCTV, typical local site) and
reports detector mAP/recall per class and, with `--violations`, how many
missing-helmet/vest workers each rule set still catches. Results:
`site-conditions.md` / `.json`. Our results: [experiments/site-conditions/](../experiments/site-conditions/).

## 2. Field test on your own photos and videos

### Collect (with permission)

- Ask the site in-charge for permission; tell workers they are being recorded for
  a university safety project; do not publish faces without consent. Keep the
  footage out of training.
- **Phone photos/videos:** record normally. When sending over WhatsApp, send as
  *Document* to keep the original quality, or send normally to test WhatsApp
  compression on purpose (and note which).
- **CCTV/DVR:** export clips from the recorder (USB) as MP4.
- Aim for **150–300 worker views across 2–3 sites**, covering:

| Cover | Examples |
| --- | --- |
| Time / light | morning, midday sun, evening, covered/indoor areas |
| Air | clear, dusty (cement, sand, demolition) |
| Distance | close (2–5 m), medium (5–15 m), far (> 15 m, CCTV) |
| PPE | helmet + vest, helmet only, vest only, none, helmet held in hand |
| Look-alikes | caps, topis, turbans, cloth head-wraps, orange/yellow shirts (not vests) |
| Scene | single worker, groups, scaffolding, workers partly behind materials |
| Camera | phone, phone over WhatsApp, CCTV day, CCTV night |

Put everything in one folder per site, e.g. `data/field/site-a/` (ignored by Git).

### Run

```bash
python scripts/field_test.py run --input data/field/site-a --output outputs/field/site-a
```

Videos are sampled every 2 seconds (`--every`), so the same moment is not counted
many times. Each frame is tagged automatically: *clear, low light, overexposed,
blurry, low resolution*.

### Label

Easiest: build the click-through labelling page, which hides the model's verdicts
so labels stay unbiased and saves answers as you go:

```bash
python scripts/field_test.py label --run outputs/field/site-a
```

Open `outputs/field/site-a/label.html`, answer every card, press **Download labels**
and copy the downloaded `workers.csv` and `frames.csv` into the run folder.

By hand instead: open `outputs/field/site-a/index.html` to browse the annotated frames. In
`workers.csv` fill, for each detected worker:

- `true_helmet`: `yes` (wearing a helmet), `no` (head visible, no helmet — a cap or
  turban is **no**), `unclear` (cannot tell from the picture)
- `true_vest`: `yes`, `no`, `unclear` (an orange shirt is **no**)

In `frames.csv` fill `missed_workers`: people in the frame the model did not box.
Two team members should label independently and resolve disagreements.

### Score

```bash
python scripts/field_test.py score --run outputs/field/site-a
```

`score.md` gives accuracy, violation precision/recall, the most dangerous error
(*violation shown green*), review rate and missed workers — overall and per
condition. This is the independent real-camera test the project was missing.

## 3. Live: phone camera or site CCTV

Phone as camera (same Wi-Fi as the laptop):

- **IP Webcam** (Android): start server → `http://PHONE-IP:8080/video`
- **DroidCam**: `http://PHONE-IP:4747/video`

```bash
ppe webcam --url http://192.168.1.23:8080/video --track --auto-visibility
```

CCTV / DVR (RTSP; ask the site for the recorder IP and a viewer account):

```bash
ppe webcam --url "rtsp://USER:PASS@192.168.1.64:554/Streaming/Channels/101" --track --auto-visibility   # Hikvision
ppe webcam --url "rtsp://USER:PASS@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0" --track --auto-visibility   # Dahua
```

Passwords in the URL are masked as `***` in every saved log and summary. RTSP uses
TCP, which copes better with weak site Wi-Fi. Use the DVR's sub-stream
(`.../102`, `subtype=1`) on a slow laptop.

On slow laptops or laggy streams the tracker now stretches its memory to the
measured analysis rate (up to 6 s evidence gap / 12 s ID lifetime), so the same
worker keeps one ID instead of raising a new alarm after every hiccup, and each
worker gets at most one violation snapshot per 30 s.

## Known local-condition risks

- **Night CCTV without colour** removes the orange/yellow of vests: in the simulated
  benchmark vest recall fell from 88% to 23%, and 26% of compliant near workers got a
  false helmet violation. Treat night alarms as "check the footage", not as proof.
- **Combined CCTV + dust + glare** ("typical local site") dropped mAP50 from 90.2% to
  66.2% with 9.7% false helmet violations. Moderate single problems (WhatsApp, dust,
  sun, low light, blur, cheap daytime CCTV) cost only 0.7–4.4 mAP50 points.
- **Caps, topis and turbans** may be mistaken for helmets — label them `no` so the
  field test measures this.
- **Far CCTV views**: workers below ~80 px tall go to review by design.
- The PPE model was trained on ~800 foreign images; local photos labelled with
  person/helmet/vest are the best way to improve it (fine-tune with them, keeping
  a separate local test set).
