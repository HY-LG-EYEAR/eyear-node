# EYEAR Node 메시지 형식 v0.2

| 버전 | 날짜 | 바뀐 점 |
|---|---|---|
| 0.1 | 2026-11-06 | 첫 합의본 (토픽·방 ID·heartbeat 1초·좌표 기준은 World Model과 합의, 2026-11-19) |
| **0.2** | **2026-11-19** | **Node가 보내는 모든 메시지에 `boot_id` 추가**, **Node 켜짐/꺼짐 메시지 `.../status` 추가 (LWT)**. 기존 필드는 그대로. 중앙이 보내는 `speak`는 0.1·0.2 둘 다 받음 |

방 장치(Node)가 보내고 받는 메시지 형식입니다. World Model·Orchestrator와 합의해 최종 시연에 쓴 형식(0.2)입니다.
형식이 바뀌면 `schema_version`을 올립니다.

- 형식 정의(JSON Schema): `schema/json/*.schema.json`
- 예시 메시지: `schema/examples/*.json`
- 가짜 송신기: 실제 장치 없이 같은 형식의 메시지를 MQTT로 보냅니다 (아래 "가짜 송신기 실행").

## 1. 한눈에 보기

```
Node ──(방 상태, 1초마다 + 바뀌면 즉시)──▶ eyear/v0/{room_id}/state          ──▶ World Model
Node ──(질문에 대한 대답 텍스트)──────────▶ eyear/v0/{room_id}/voice/reply    ──▶ Orchestrator
Node ──("하이 엘지" 뒤 발화 텍스트)────────▶ eyear/v0/{room_id}/voice/command  ──▶ Orchestrator
중앙 ──(Node 스피커로 말할 문장)──────────▶ eyear/v0/{room_id}/speak          ──▶ Node
Node ──(켜짐/꺼짐, 보관 메시지)────────────▶ eyear/v0/{room_id}/status         ──▶ 모두   (0.2)
```

- 원본 영상·음성은 보내지 않습니다. 의미 정보(누가, 어떤 자세, 어두움 등)와 인식한 텍스트만 보냅니다.
- 방 ID: `room1`, `room2`, `living`, `laundry`. 실물 Node는 `room1`뿐이고 나머지는 가짜 송신기가 채웁니다.
- 모든 값은 JSON, 시각은 시간대가 포함된 ISO 8601 (`2026-10-30T22:00:00+09:00`).
- **`boot_id` (0.2)**: Node 프로그램을 켤 때마다 새로 정해지는 ID입니다. Node가 보내는 모든 메시지(state, voice/reply, voice/command, status)에 들어 있습니다.
  `boot_id`가 바뀌었으면 Node가 다시 켜진 것이고, 이때 `seq`도 0부터 다시 시작합니다. (`seq`가 건너뛰었는데 `boot_id`가 같으면 메시지 유실)
- **시계**: Node 노트북은 macOS 자동 시간 설정으로 시간 서버(`time.apple.com`)에 맞춥니다. 시연 전에 `sntp time.apple.com`으로 차이를 확인합니다 (0.1초 이내 목표).

### Node 켜짐/꺼짐 (`.../status`, 0.2)

```json
{ "schema_version": "0.2", "boot_id": "b0000000-…", "event_id": "…", "node_id": "node_room1", "room_id": "room1",
  "timestamp": "…", "type": "NODE_STATUS", "online": true }
```

- **보관(retain) 메시지**라서, 나중에 구독을 시작해도 마지막 상태를 바로 받습니다.
- Node가 켜지면 `online: true`, 정상 종료하면 `online: false`를 직접 보냅니다.
- **갑자기 끊기면**(프로그램 비정상 종료, 노트북·네트워크 끊김) **브로커가 미리 맡아 둔 `online: false`를 대신 보냅니다 (MQTT LWT).**
  프로그램이 죽으면 바로, 네트워크가 끊기면 약 8초 안에 옵니다. 이 경우 `timestamp`는 Node가 연결했을 때 시각이므로, 끊긴 시각은 받은 시각으로 판단해 주세요.
- 브로커 자체가 꺼지면 이 메시지도 못 보내므로, 받는 쪽은 "3초 동안 조용하면 UNKNOWN"도 함께 씁니다.

## 2. 방 상태 메시지 (`.../state`)

**매 메시지가 방 전체 스냅샷**입니다. 메시지 하나만 받아도 방 상태를 알 수 있고, 중간에 몇 개를 놓쳐도 다음 메시지로 복구됩니다.

```json
{
  "schema_version": "0.2",
  "boot_id": "b0000000-0000-4000-8000-000000000001",
  "event_id": "6f1c2a7e-0d3b-4b8e-9a51-2c4d8e9f0a11",
  "node_id": "node_room1",
  "room_id": "room1",
  "timestamp": "2026-10-30T22:00:40+09:00",
  "seq": 2,
  "event_type": "STATE_CHANGE",
  "changes": [
    { "type": "POSTURE_CHANGED", "track_id": 1 },
    { "type": "ACTIVITY_CHANGED", "track_id": 1 }
  ],
  "occupancy": { "state": "OCCUPIED", "confidence": 0.97 },
  "persons": [
    {
      "track_id": 1,
      "identity": "MEMBER_D",
      "identity_confidence": 0.92,
      "identity_source": "FACE",
      "posture": "LYING",
      "posture_confidence": 0.84,
      "motion": "SLIGHT",
      "activity": "RESTING",
      "activity_confidence": 0.80,
      "position": { "x": 2.40, "y": 2.67 }
    }
  ],
  "audio": { "context": "SILENT", "confidence": 0.80 },
  "light": "BRIGHT"
}
```

| 필드 | 의미 |
|---|---|
| `event_id` | 메시지마다 새 UUID. 중복 수신 걸러낼 때 사용 |
| `seq` | Node별 일련번호, 1씩 증가. 번호가 빠지면 유실, 갑자기 작아지면 Node 재시작 |
| `event_type` | `HEARTBEAT`(변화 없음, 1초마다) / `STATE_CHANGE`(무언가 바뀜, 즉시) |
| `changes` | 바뀐 것 목록. HEARTBEAT면 빈 리스트 |
| `occupancy` | **방 단위 재실.** 사람이 있는지만 볼 때(로봇청소기, 세탁기)는 이것만 보면 됨 |
| `persons` | 위치·신원을 추적 중인 사람들. 방을 나간 사람은 빠짐 |
| `track_id` | Node 안에서 사람을 구분하는 번호. **방마다 따로 매김** (거실의 1번 ≠ 방1의 1번) |
| `identity` | `MEMBER_A`~`MEMBER_D`(가족), `UNKNOWN`(판단 불가), `GUEST`(미등록 인물) |
| `identity_source` | `FACE`(얼굴), `VOICE`(목소리), `TRACK_CARRIED`(얼굴로 확인한 뒤 어둠 속에서 레이더로 이어받음), `UNKNOWN` |
| `posture` | `STANDING` `SITTING` `LYING` `WALKING` `UNKNOWN` |
| `motion` | 레이더 기준 움직임 (최근 3초): `STILL`(가만히) `SLIGHT`(뒤척임·서서 흔들림) `ACTIVE`(걷기 등) `UNKNOWN` |
| `activity` | `RESTING`(휴식, 잠과 구분하지 않음) `OTHER` `UNKNOWN` |
| `position` | 방 기준 좌표(미터, 아래 "좌표 기준"). 레이더가 위치를 모르거나 설치 정보가 없으면 `null` |
| `audio.context` | `SILENT` `SPEECH` `CONVERSATION` `MUSIC` `TV` `LOUD_NOISE` `UNKNOWN` |
| `light` | `DARK` `DIM` `BRIGHT` `UNKNOWN` |
| `*_confidence` | 신뢰도 0~1 |

### changes 종류

| type | 단위 | 언제 |
|---|---|---|
| `PERSON_ENTERED` / `PERSON_LEFT` | 사람 (`track_id` 있음) | 들어옴 / 나감 |
| `IDENTITY_CHANGED` | 사람 | 신원 또는 신원 출처가 바뀜 (예: 소등 후 `FACE` → `TRACK_CARRIED`) |
| `POSTURE_CHANGED` | 사람 | 자세가 바뀜 |
| `ACTIVITY_CHANGED` | 사람 | 예: `OTHER` → `RESTING` (중앙이 수면 질문을 할 계기) |
| `OCCUPANCY_CHANGED` | 방 (`track_id: null`) | 재실 상태가 바뀜 |
| `AUDIO_CHANGED` / `LIGHT_CHANGED` | 방 | 소리 환경 / 밝기가 바뀜 |

신뢰도나 위치, `motion`만 바뀐 경우는 변화로 치지 않습니다 (heartbeat에 최신 값이 담김).

### 알아 두면 좋은 상황

- **`occupancy: OCCUPIED` + `persons: []`**: 가만히 누운 사람을 위치 레이더가 놓쳤지만, 재실 레이더는 사람이 있다고 판단한 상태입니다. "사람 있음"으로 처리해 주세요.
- **`UNKNOWN`**: 센서가 없거나 판단할 수 없다는 뜻입니다. 빈 방이나 특정 값으로 추측하지 말아 주세요. 예: `occupancy.state: UNKNOWN`은 "빈 방"이 아닙니다.
- 어두울 때는 신원이 `TRACK_CARRIED`가 되고 신뢰도가 낮아집니다. 불이 켜지면 다시 `FACE`로 돌아옵니다.
  - 카메라가 사람을 못 보는 동안(불 꺼짐, 이불, 카메라 밖)에도 레이더가 사람을 감지하면, 밝을 때 본 사람을 그대로 이어서 보냅니다.
    이때 `posture`는 `UNKNOWN`(보이지 않으므로 지어내지 않음)이고, `RESTING`은 크게 움직이지(`ACTIVE` 3초 이상) 않는 동안 유지됩니다.
  - 처음부터 어두운 방에 들어온 사람은 `identity: UNKNOWN`입니다.
  - **목소리로 신원 확인** (2026-11-23): 얼굴이 안 보일 때 "하이 엘지" 명령이나 질문의 대답을 말하면, 목소리로 누구인지 확인해
    30초 동안 `identity_source: VOICE`로 보냅니다 (예: 어둠 속 t5 "하이 엘지, 불 켜줘"). 그 뒤에는 `TRACK_CARRIED`로 이어갑니다.
    "응"처럼 1초보다 짧은 말이나 확신이 없으면 바꾸지 않습니다. 얼굴이 보이면 `FACE`가 우선입니다. 메시지 형식은 그대로입니다.
- **재실 판단** (2026-11-12 실측 반영):
  - **들어옴**: 카메라나 위치 레이더(LD2450)가 방 **앞쪽**에서 사람을 봐야 `OCCUPIED`가 됩니다.
    재실 레이더(LD2410C)는 레이더 **뒤쪽(벽 너머)** 사람도 잡기 때문에 혼자서는 시작하지 않습니다.
  - **머무름**: 한 번 들어온 사람은 카메라에 안 보여도(불 꺼짐, 이불) 재실 레이더나 위치 레이더가 감지하는 동안 `OCCUPIED`입니다.
  - **누워 있던 사람** (2026-11-19 시연 공간 실측 반영): 어둠 속에서 1분쯤 가만히 누워 있으면 두 레이더 모두 놓칠 수 있습니다.
    그래서 누워 있던 사람은 **문 쪽으로 나간 움직임**(방 안쪽에서 시작해 문 근처에서 사라진 움직임)이 있어야 나간 것으로 봅니다.
    그 전까지는 센서가 못 봐도 `OCCUPIED`를 유지하고, 이때 신뢰도는 **0.6**입니다 ("나간 흔적이 없어 있다고 봄").
    다른 사람이 문으로 들어왔다 나가는 것은 누운 사람이 나간 것으로 치지 않습니다.
  - **나감**: 재실 레이더까지 "없음"이 되거나, 위치 레이더가 **걸어가던 사람을 놓친 뒤 약 6~7초** 동안 다시 못 보면 `EMPTY`입니다.
  - 위치 레이더에만 보이는 대상은 무시합니다 (두 레이더끼리 간섭으로 가끔 가짜 대상이 생김).
  - `OCCUPIED` 신뢰도: 카메라+재실 레이더 0.95, 레이더로 유지 0.8~0.85, 위치 레이더만 0.7, 나간 흔적 없음 0.6.
  - `EMPTY` 신뢰도가 0.6이면 "재실 레이더는 무언가를 잡지만 방 안이 아닐 가능성이 높음"이라는 뜻입니다.
- 방1 Node는 레이더에서 **3.75m 안**만 봅니다 (벽 너머 사람이 잡혀서 제한). 사람이 나간 뒤 `EMPTY`가 되기까지 최소 5초 걸립니다.

### 좌표 기준 (2026-11-12 확정)
- **평면도를 위에서 내려다본 2D, 단위 미터**
- **원점 (0, 0) = 평면도에서 각 방의 왼쪽 아래 모서리**, **x = 평면도 오른쪽**, **y = 평면도 위쪽**
- 기준 평면도는 시나리오 시뮬레이션의 평면도(방1·방2·거실·세탁실)입니다.
- 집 전체 좌표 = 방 좌표 + (평면도에서 그 방의 왼쪽 아래 모서리 위치). 3D 엔진(y가 위쪽)에서는 평면도 (x, y)를 (x, −z) 등으로 바꿔 쓰면 됩니다.
- 레이더 설치 위치·방향은 Node 설정(`config/radar.yaml`의 `installation`)에 있고, 시연 설치 때 실측해 넣습니다. 그 전까지 `position`은 `null`입니다.
- **`activity: RESTING`**: 카메라 기준으로 누운 자세(`LYING`)이고, 이미지–문장 매칭 모델(MobileCLIP)도 "침대에서 쉬는 중"이라고 판단하는 상태가 **5초 이상** 이어질 때 보냅니다.
  - 잠과 휴식은 구분하지 않습니다. 수면 여부는 중앙이 음성으로 물어봐 주세요.
  - 일어난 자세가 **2초 이상** 이어질 때만 `OTHER`로 바뀝니다. 뒤척임이나 이불 때문에 잠깐 자세를 놓쳐도 `RESTING`이 깜빡이지 않습니다.
    따라서 `ACTIVITY_CHANGED`로 `RESTING`이 새로 들어오는 것은 "새로운 휴식 1회"로 봐도 됩니다.
  - 서 있음·앉음·걷기는 `OTHER`입니다. 누워 있지만 두 판단이 엇갈리면 `UNKNOWN`입니다.
  - 불이 꺼진 뒤 휴식 상태를 이어 가는 것은 레이더가 붙은 뒤(M5·M6)에 합니다.
- **방1 실제 Node의 `track_id`**: 방1에는 한 명만 있다고 가정해, 카메라가 사람을 잠깐 놓치거나 다시 잡아도 같은 번호를 유지합니다.
  카메라가 3초 넘게 사람을 못 보면 `PERSON_LEFT`가 나가고, 다음에 나타나는 사람은 새 번호입니다.
  이불을 덮으면 카메라가 사람을 놓칠 수 있는데, 레이더가 붙으면(M5) 재실(`occupancy`)은 레이더가 이어받습니다.
- **`audio.context`**: 1초마다 소리 종류를 판단하고 최근 3초의 다수결을 보냅니다.
  - 사전 학습 모델(YAMNet)은 말하는 사람 수를 세지 못해서, 대화도 대부분 `SPEECH`로 나옵니다. TV 소리도 `SPEECH`나 `MUSIC`으로 나오기 쉽습니다.
  - 키보드 소리처럼 어느 종류에도 해당하지 않으면 `UNKNOWN`입니다.
  - Node가 스피커로 말하는 동안에는 자기 목소리를 분류하지 않고 직전 값을 유지합니다.

### JSON Schema로는 표현되지 않는 규칙 (보내는 쪽이 지킴)

- `HEARTBEAT`면 `changes`가 비어 있고, `STATE_CHANGE`면 1개 이상 있음
- 사람 단위 change에는 `track_id`가 있고, 방 단위 change에는 `track_id: null`
- `persons`에 사람이 있으면 `occupancy.state`는 `EMPTY`가 아님
- `identity`가 `UNKNOWN`이면 `identity_source`도 `UNKNOWN` (그 반대도)
- 한 메시지 안에서 `track_id`는 중복되지 않음

## 3. 음성 메시지

### 중앙 → Node: 말할 문장 (`.../speak`)

```json
{
  "schema_version": "0.1",
  "command_id": "00000000-0000-4000-8000-0000000000c1",
  "timestamp": "2026-10-30T22:00:42+09:00",
  "text": "A님, 주무실 건가요?",
  "expect_reply": true,
  "listen_seconds": 5
}
```

- 중앙은 음성이 아니라 **텍스트**를 보내고, Node가 스피커로 읽습니다.
- `expect_reply: true`면 Node가 말을 끝낸 뒤 최대 `listen_seconds`초(최대 10초) 동안 듣고 `voice/reply`로 대답을 보냅니다.
- 대답이 필요 없는 안내("네, 불을 켤게요")는 `expect_reply: false`로 보내 주세요.
- `command_id`는 중앙이 만듭니다(UUID). 대답에 그대로 돌아옵니다.

### Node → 중앙: 질문에 대한 대답 (`.../voice/reply`)

```json
{ "schema_version": "0.1", "event_id": "...", "node_id": "node_room1", "room_id": "room1",
  "timestamp": "...", "type": "VOICE_REPLY",
  "command_id": "00000000-0000-4000-8000-0000000000c1",
  "text": "응", "confidence": 0.72, "no_response": false }
```

- 응답이 없으면 `text: null`, `confidence: null`, `no_response: true`입니다.
- Node는 들은 말을 텍스트로 옮기기만 합니다. "응/네/어/그래"가 긍정인지는 **중앙이 해석**합니다.
- 실측 결과(2026-11-06, 2026-11-11, Whisper small) 해석할 때 주의할 점:
  - 인식기가 억양에 따라 **문장부호를 붙입니다**: `응.`, `응?`, `아니.` → 문장부호는 무시하고 해석해 주세요.
  - 짧은 대답은 **신뢰도가 낮게** 나옵니다. 침대(노트북에서 약 2m)에서 `응.` 0.48~0.62, `네.` 0.55, `아니.` 0.79.
    0.3 안팎도 정상적인 대답일 수 있으니 기준을 너무 높게 잡지 말아 주세요.
  - 2026-11-11 개선 뒤 침대 거리에서 응·네·아니 7번 + 무응답 1번을 모두 맞혔습니다 (한 사람 기준, 팀원 측정은 단계 8).
    다만 **한 글자 대답("응", "네")이 여전히 가장 어렵습니다.** 질문 문장을 "주무실 거면 '네'라고 말씀해 주세요"처럼
    대답 형태를 알려 주는 쪽으로 만들면 더 안정적입니다.
  - 기침이나 잡음은 대답으로 보내지 않고 계속 듣습니다. `listen_seconds` 안에 말이 없으면 `no_response`를 보냅니다.
  - 아주 작게 말해 말소리 구간을 못 찾으면, 마감 때 들은 소리 전체를 한 번 더 인식합니다. 이때 대답은 **마감 후 약 0.7초 늦게** 옵니다.
    질문을 보낸 뒤 `no_response`를 기다리는 시간은 "말하는 시간 + `listen_seconds` + 2초" 정도로 넉넉히 잡아 주세요.
  - 대답을 듣는 중에는 "하이 엘지"를 감지하지 않습니다. 이때 들린 말은 모두 대답으로 보냅니다.

### Node → 중앙: "하이 엘지" 뒤 발화 (`.../voice/command`)

```json
{ "schema_version": "0.1", "event_id": "...", "node_id": "node_room1", "room_id": "room1",
  "timestamp": "...", "type": "VOICE_COMMAND", "text": "불 켜줘", "confidence": 0.81 }
```

- `text`에는 웨이크워드를 뺀 문장만 들어 있습니다.
- "하이 엘지, 불 켜줘"처럼 한 번에 말해도 되고, "하이 엘지"만 말한 뒤 5초 안에 명령을 말해도 됩니다.
- "하이 엘지"가 없는 말은 Node 안에서 버리고 아무것도 보내지 않습니다.
- 누가 말했는지는 담지 않습니다 (방에 1명이라고 가정). 필요하면 같은 방 상태 메시지의 `persons`를 보세요.

## 4. 가짜 송신기 실행

로컬 개발용 준비 (macOS 기준, 한 번만). 시연에서는 AWS EC2의 브로커를 씁니다:

```bash
brew install mosquitto
# Homebrew 설치본에는 설정 파일이 없어서 서비스가 바로 꺼짐 → 최소 설정 파일 생성 (이 노트북 안에서만 접속 허용)
printf 'listener 1883 localhost\nallow_anonymous true\n' > /opt/homebrew/etc/mosquitto/mosquitto.conf
brew services start mosquitto        # 로컬 MQTT 브로커 (localhost:1883)
brew services list | grep mosquitto  # "started"인지 확인 ("error"면 위 설정 파일 확인)
python3.11 -m venv ~/.venvs/eyear-node
~/.venvs/eyear-node/bin/pip install -e ".[dev]"
```

실행 (저장소 폴더에서):

```bash
PY=~/.venvs/eyear-node/bin/python
$PY -m publisher.fake_sender --mqtt localhost              # 시나리오 t0~t7을 5초 간격으로 재생
$PY -m publisher.fake_sender --mqtt localhost --step       # Enter를 누를 때마다 다음 단계
$PY -m publisher.fake_sender --mqtt localhost --reply none # 질문에 대답하지 않음
$PY -m publisher.fake_sender --mqtt localhost --mode random --seed 1   # 무작위 상태 변화 (견고성 테스트)
$PY -m publisher.fake_sender --jsonl out/run.jsonl         # MQTT 없이 파일로만 기록
```

받는 쪽 확인:

```bash
mosquitto_sub -t 'eyear/#' -v
```

- 시나리오 단계마다 화면에 "기대: ..."로 중앙이 할 일이 표시됩니다. 시나리오 내용은 `publisher/scenarios/summer_evening.yaml`에서 읽고 고칠 수 있습니다.
- `--mqtt`를 주면 가짜 음성 Node도 함께 돕니다. 중앙이 `eyear/v0/room1/speak`로 질문을 보내면 1.5초 뒤 `--reply` 값(기본 "응")으로 대답합니다.
- 중앙 없이 질문을 흉내 내 보려면:
  `mosquitto_pub -t eyear/v0/room1/speak -f schema/examples/speak_command_question.json`

## 5. 실제 Node 실행 (방1)

카메라·마이크·스피커가 있는 노트북에서 실제 센서로 같은 형식의 메시지를 보냅니다.

```bash
~/.venvs/eyear-node/bin/pip install -e ".[dev,vision,audio,resting]"   # 처음 한 번
PY=~/.venvs/eyear-node/bin/python
$PY main.py --mqtt localhost               # 카메라 창 + 마이크 + 음성 대화 (room1)
$PY main.py --mqtt localhost --no-camera   # 마이크만 (재실·신원·밝기 = UNKNOWN)
$PY main.py --mqtt localhost --no-audio    # 카메라만 (소리 = UNKNOWN, 음성 대화 없음)
$PY main.py --mqtt localhost --no-resting  # 휴식 판단(MobileCLIP) 끔 → 누움은 activity UNKNOWN
```

- 모델 파일은 `data/models/`에 따로 받아야 합니다 (`pose_landmarker_full.task`, `yamnet.tflite`, 없으면 받는 명령을 알려 줌).
- 목소리 신원(화자 식별)은 선택입니다. 설치·모델·등록이 없으면 자동으로 꺼집니다.
  ```bash
  ~/.venvs/eyear-node/bin/pip install -e ".[speaker]"
  mkdir -p data/models/speaker && curl -L -o data/models/speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
  $PY -m audio.enroll_voice --name MEMBER_D    # 본인 동의 후 문장 5개 읽기 (녹음은 저장 안 함, 특징값만)
  $PY -m audio.enroll_voice --test             # 말하면 누구로 판단하는지 확인
  ```
- 센서를 끄거나, 센서 결과가 3초 넘게 오지 않으면 그 값은 `UNKNOWN`으로 나갑니다.

## 6. 합의된 인터페이스

| 항목 | 내용 |
|---|---|
| 토픽 이름 | `eyear/v0/{room_id}/state`, `.../status`, `.../voice/reply`, `.../voice/command`, `.../speak` (1절) |
| 방 ID | `room1` `room2` `living` `laundry` |
| 좌표 원점·축 방향 | 평면도에서 방의 왼쪽 아래 모서리가 원점, x 오른쪽, y 위쪽, 미터 |
| heartbeat 주기 | 1초 (상태가 바뀌면 즉시) |
| 재시작·끊김 감지 | `boot_id`, `seq`, `.../status`(보관 메시지 + LWT) |
| MQTT 브로커 | AWS EC2의 Mosquitto (아이디·비밀번호: 환경 변수 `EYEAR_MQTT_USER`, `EYEAR_MQTT_PASSWORD`) |
| 가족 표기 | `MEMBER_A`~`MEMBER_D` (예약어 `UNKNOWN`, `GUEST`) |
| 음성 메시지 | 3절, 듣기 시간 기본 5초 |
