# EYEAR Node

Room-level sensing, local perception, and voice I/O for [EYEAR](https://github.com/HY-LG-EYEAR).

**Maintainer:** Banseok Shin

The Node runs in each room. It turns camera, microphone, and two mmWave radars into a semantic room state (who is there, where, in what posture, whether they are resting, how bright and how loud the room is) and publishes it to the World Model over MQTT. It also speaks the Orchestrator's questions and returns what it heard as text.

**Raw video and audio never leave the Node.** Only labels such as `MEMBER_D · LYING · RESTING` and recognized text are sent. When a sensor is missing or unsure, the Node sends `UNKNOWN` or a lower confidence instead of guessing.

**Status:** used in the final demo. A physical Node in Room 1 publishes to the MQTT broker on AWS EC2, and the World Model, Orchestrator, and appliance simulator react to it end to end. Message schema **0.2**.

## What it does

| Sensor | What | Pre-trained model / processing | Output |
| --- | --- | --- | --- |
| Camera | Identity (face) | insightface `buffalo_l` (SCRFD + ArcFace), compared with enrolled family | `identity`, `identity_source: FACE` |
| Camera | Posture | MediaPipe Pose (33 landmarks) + angle rules | `STANDING` · `SITTING` · `LYING` |
| Camera | Resting | MobileCLIP2-S2 zero-shot image–text matching, cross-checked with `LYING` for 5 s | `activity: RESTING` |
| Camera | Brightness | Mean luminance thresholds | `DARK` · `DIM` · `BRIGHT` |
| Radar LD2410C | Presence (incl. still people) | Moving/still energy | `occupancy` |
| Radar LD2450 | Position (up to 3 people) | x, y, speed → median, room coordinates | `position`, entered/left |
| Microphone | Sound context | YAMNet (521 classes) → EYEAR classes | `SPEECH` · `MUSIC` · `SILENT` … |
| Microphone | Speech | WebRTC VAD + faster-whisper `small` (CPU, int8), "Hi LG" wake phrase | reply / command text |
| Microphone | Identity (voice) | 3D-Speaker CAM++ via sherpa-onnx | `identity_source: VOICE` |
| Speaker | Speech output | macOS Korean text-to-speech | Orchestrator's sentence |

No model is trained by the team. The team's work is the fusion rules, state-change detection, and message format.

**Fusion highlights** (`fusion/fuse.py`): when the light goes off, the radars carry the face-identified person (`identity_source: TRACK_CARRIED`) and the camera re-confirms when the light comes back (`FACE`). The two radars are mounted 10 cm apart vertically to avoid interference, limited to 3.75 m to ignore people behind walls, and a lying person is kept as `OCCUPIED` (confidence 0.6) until an exit through the door is seen.

## Interface

| Direction | MQTT topic | Message |
| --- | --- | --- |
| Node → World Model | `eyear/v0/{room_id}/state` | Room snapshot, every 1 s and on change |
| Node → all | `eyear/v0/{room_id}/status` | Online/offline (retained, LWT) |
| Orchestrator → Node | `eyear/v0/{room_id}/speak` | Sentence to speak, optional reply window |
| Node → Orchestrator | `eyear/v0/{room_id}/voice/reply` | Recognized reply text, or no response |
| Node → Orchestrator | `eyear/v0/{room_id}/voice/command` | Text after "Hi LG" |
| App → Node (home Wi-Fi) | HTTP `:8770` `/v1/family/...` | Face photos and voice clips → features only |

- [Message specification](docs/schema_v0.md) (Korean) · [JSON Schemas](schema/json/) · [Message examples](schema/examples/)
- [Enrollment API, app → Node](docs/enroll_api.md) (Korean)

## Run

Python 3.11 on macOS (camera, microphone, and speaker of the laptop are used as the Node's sensors).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,vision,audio,radar,resting,speaker,enroll]"

export EYEAR_MQTT_USER=...  EYEAR_MQTT_PASSWORD=...     # broker credentials
python main.py --mqtt <broker-host>                      # real Node for room1
python main.py --mqtt <broker-host> --no-radar           # without radars (position = null)
python -m enroll.server                                  # enrollment server for the app (prints a 6-digit pairing code)
pytest                                                   # tests (slow model tests: pytest -m slow)
```

Model files go in `data/models/` (the Node prints the download command if one is missing). `data/` holds face and voice features and is never committed.

**Without the hardware:**

```bash
pip install -e ".[dev]"
python -m publisher.fake_sender --mqtt <broker-host>                 # scripted scenario t0–t7, all rooms
python -m recorder.replay recorder/samples/2026-11-19_room1_rest_passerby.jsonl --mqtt <broker-host>
```

The replay sample is a 227-second recording of the real Node (semantic messages only).

## Code

| Directory | Purpose |
| --- | --- |
| `main.py` | Starts the Node: sensors → fusion → MQTT, and the voice session |
| `vision/` | Camera, face identification, posture, resting check, brightness |
| `audio/` | Sound context, speech detection and recognition, wake phrase, speaker identification, text-to-speech, voice sessions |
| `radar/` | LD2450 and LD2410C frame parsers, serial sources, mock radar |
| `fusion/` | Room-state fusion, identity carry-over, change detection |
| `publisher/` | MQTT/JSONL output, fake sender for other rooms |
| `recorder/` | Replay of recorded semantic messages, sample recording |
| `enroll/` | Family face/voice enrollment server for the app |
| `schema/` | Pydantic message models (source of truth), generated JSON Schemas, examples |
| `config/` | Camera, audio, radar installation, and family settings |
| `docs/` | Message and enrollment API specifications (Korean) |
| `tests/` | Unit tests |

**Developer tools:** `python -m radar.monitor --list` (find radar ports), `radar.view` (top-down radar view), `radar.ld2410c_config` (LD2410C range and engineering mode), `vision.demo` (camera pipeline only), `vision.enroll` and `audio.enroll_voice` (enroll from the command line), `audio.listen` (speech recognition check).
