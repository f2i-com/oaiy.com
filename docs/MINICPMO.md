# MiniCPM-o 5.5: a model that hears and speaks itself

OpenBMB's [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) (Apache-2.0) takes sound in and gives sound
out. It hears the caller second by second, decides when it is its turn, and speaks in a voice of its own, with no
speech recognition or text-to-speech in between. OAIY can have it answer phone calls in place of the Agent's model and
OAIY Voice. It is optional: calls work as before until you choose it.

| Part | File | What it does |
| --- | --- | --- |
| Language model | `MiniCPM-o-5_5-Q4_K_M.gguf`, 21.2 GB | Qwen3.5-family mixture of experts (`qwen35moe`, 35B with 3B active). It also chats in text, like any other model |
| Ears | `audio/MiniCPM-o-5_5-audio-F16.gguf` | A streaming Whisper-family encoder: each second of sound as a few rows for the language model |
| Speech decoder | `tts/MiniCPM-o-5_5-tts-F16.gguf` | The language model's words and thoughts to 25 audio codes a second |
| Voice | `token2wav-gguf/` | The codes to 24 kHz sound |

It has eight voices in OAIY ([below](#its-voice)), speaks English and Chinese, and needs a **32 GB graphics card** for calls (about 24 GB with everything
loaded). OAIY loads it at every start while it is chosen, in place of the chat model chosen in Engines, so other models that need the same card wait or do not fit.

**It streams both ways.** The caller's sound goes in a second at a time for as long as the call lasts, also while the model
speaks, and its own sound comes out as it is made, before the sentence is finished. It can call a tool while it speaks. It
decides once a second, so an answer begins about a second after the caller stops. It hears the caller while it speaks, and
decides itself whether to stop: OAIY does not cut it. Tested in the middle of a story, it went on through a "yeah", went
quiet in the second it was told to stop or the one after, and answered what it was asked instead.

**On an RTX 5090** it deals with a second of the call in 0.08 s while it listens and in about 0.2 s while it speaks (0.5 s
at most, with a tool call), so it keeps up with room to spare. It loads in half a minute, reads a front desk's
instructions in under a second and begins the greeting a second after that. Ten minutes of talk took no more memory than
one. A call of some 45 minutes fills what it can hold in mind: it then reads its instructions and the last 12 minutes or
so again, which takes a few seconds, and goes on.

## Set it up

1. **Engines → Get models → Chat → MiniCPM-o 5.5** (23.6 GB). With the files already on your computer, add the
   `MiniCPM-o-5_5-Q4_K_M.gguf` instead: its other parts are found in the folders beside it, as OpenBMB lays them out.
2. **Hours & Services → How the phone sounds → Who talks to callers**: choose it. It loads at once and answers from the next call.
3. To go back, choose **OAIY Voice** there.

## Its voice

With the model chosen, **Who talks to callers** shows its voices: its own (Original) and seven made for OAIY: Clara, Ivy,
Ruth, Daniel, Marcus, Leo and Arthur. Each can be made lower or higher, in two steps each way. The speaker button plays the
model itself saying a line so. That is a recording: it needs no model loaded and disturbs no call. A choice is saved at
once and used from the next call. The model takes about three seconds to change voice (longer on a busy computer), which
it does right away unless a call is going on.

- **How fast it speaks, and with how much feeling, is the model's own.** It has no setting for either.
- **The voices are nobody's.** They were designed from written descriptions with Qwen3-TTS VoiceDesign, not copied from a
  person. The model speaks in each as it does in its own: from a few seconds of that voice.
- Your own clips, the Low VRAM voices and voice effects such as `[laugh]` are OAIY Voice's, and do not apply to it: it says
  a greeting without them.

## On a call

- The model hears the call itself. It gets what your Agent would: your instructions for calls, the front desk's brief, what
  is known about the caller, and the call's tools (booking requests, business lookups, reaching the owner, messages,
  ending the call). Your Agent page runs those tools, with the same checks and your own flows before or in place of them.
- **It writes down what the caller says, too.** That is the record Aokie checks a booking against, so it is written by the
  one that heard them. Each thing they say takes it about 0.3 s, in the time between the call's seconds, and the
  conversation does not know of it. OAIY Voice's speech recognition writes it instead when the model takes longer than
  3.5 seconds or fails, so keep it installed; a Low VRAM engine is enough.
- **OAIY Voice and your Agent take over** when the model is not loaded, does not take the call within five seconds, falls more than six
  seconds behind, or stops. The call goes on, in the other voice, from whatever nothing has come of yet: what the caller said, a
  tool's result, or the goodbye.
- While it is chosen and loaded, a phone that rings does not have OAIY's engine load your Agent's model instead.
- A model that is not loaded is never loaded during a call: it is loaded once the call is over, for the next one. After a restart of
  OAIY, calls are its own again a minute or so later, once Engines has loaded what it starts with.
- Two things stay as strict as before. It cannot tell a caller they are being put through before the owner has accepted (that is cut
  before it is heard, and a true line said instead). And a desk that books on the call (FormLogic Dog Walking and
  Appointments) is always answered by your Agent, because each line there is checked before it is said.
- A goodbye it has said itself is not said again as it ends the call: the phone hangs up once that has played.

How the desktop and the page share such a call is in [Phone calls](CALLS.md#a-model-that-talks-to-the-caller-itself).

## For programs: `/v1/omni/sessions`

A live conversation on the engines' gateway. One at a time: while it goes on, other requests to that model are answered
503 (`busy`). A client that closes the connection before its conversation has begun (the model may be at a long reply) gives
it up, and the others are answered again.

`POST /v1/omni/sessions` with `{model, instructions, tools, temperature, seed, speak_over, voice}` (`tools` in OpenAI's
form) answers with one stream of server-sent events, each a JSON object with a `type`. Closing the stream ends the
conversation.

`voice` is `{made, sample}`, both base64, for another voice than the model's own: `made` is what the voice is made from (the
form is in `omni/voice/made.rs`; OAIY's are the `.voice` files in `platform/desktop/src-tauri/resources/voices/minicpm-o/`) and
`sample` a recording of it, 1 to 10 seconds of mono PCM16 WAV at 16 kHz, which the model hears in its instructions. The first
conversation in a voice begins about three seconds later than the next.

| Event | |
| --- | --- |
| `session` | The instructions are read and it listens: `{id, model, context_length, input, output, ends_after_seconds}`, the formats of the sound both ways among them |
| `listening`, `speaking` | What it chose for the second just heard (`sure`: how sure it was) |
| `text`, `audio` | What it says: its words, and base64 PCM16 at 24 kHz |
| `line` | A line of yours (`say`) begins |
| `turn_end` | It has finished (`hushed`: it was told to stop) |
| `tool_call` | `{id, name, arguments}`; answer with `results`. `tool_call_unread`: one that could not be read (it is told) |
| `done` | A second is dealt with: `{seconds, tokens}` |
| `error` | It is over, and why |

`POST /v1/omni/sessions/{id}/units` gives it the next second: `{audio, results, notes, say, hush}`. `audio` is up to a
second of base64 PCM16 at 16 kHz; `results` is `[{id, content}]`; `notes` are things it is to know, which the other side does not
hear; `say` is lines to say word for word; `hush` stops what it is saying. Send a second each second, silence too: its sense
of time is the seconds it is given. After 20 seconds with none the conversation ends. `DELETE /v1/omni/sessions/{id}`
ends it at once.

`POST /v1/omni/sessions/{id}/transcriptions` has the model write down something that was said: `{audio}`, up to 30 seconds
of base64 PCM16 at 16 kHz, answered with `{text}` (empty where nobody speaks). It is done between the seconds, which come
first, and leaves the conversation as it was. After 3 seconds without time for it the answer is an error.

## How it is built

`crates/oaiy-llm-server/src/omni/`:

- `hearing/`: the audio encoder, streaming: each second is heard with what the seconds before it left in its caches.
- `session.rs`: the conversation as OpenBMB's duplex protocol has it: a unit a second, in which the model listens or
  speaks, with tool calls and their results between units.
- `talker/`: the speech decoder, a 20-layer Llama that reads the words with the language model's hidden states.
- `voice/`: the codes to sound: a conformer encoder, a flow-matching transformer and a HiFT vocoder.
  Another voice is made from a recording's speech codes, its mel spectrogram and its speaker vector, some 50 KB
  (`voice/made.rs`): the same networks hear them once, and what that leaves in their caches is the voice.
- `speech.rs`: the three as one voice and one pair of ears. The language model's part is `engines/qwen/live.rs`.

All of it reads the published files in place. On a GPU each part runs as chained compute passes; without one, on the
processor (correct, and too slow for a call).
