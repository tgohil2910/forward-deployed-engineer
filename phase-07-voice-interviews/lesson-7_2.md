_Forward Deployed Engineer · Phase 7 · Step 13B_

  # 7.2 Step 13B: Voice AI Latency Budget, Streaming TTS, Voice Prompting & State (15 Core Lessons)

  > Hit <500ms voice-to-voice responsiveness: engineer sentence-chunked TTS, speculative replies, filler phrases, voice-optimized system prompts, tool latency masking, confirm/correct flows & multi-agent handoffs.

  

  
  

## 01 Learning Objectives

- Budget and measure end-to-end voice-to-voice latency prioritizing Time-to-First-Audio (TTFA) over full completion time.
- Stream LLM text incrementally into sentence/clause chunks feeding streaming TTS models without robotic pauses.
- Write concise, spoken-first voice system prompts with structured date/number confirmation, speculative replies, filler-phrase masking for slow APIs, and clean call-ending signals.

## 02 Latency Budgeting, TTFA & Streaming LLM-to-TTS Chunking

In voice, **Time-to-First-Audio (TTFA)** governs whether a conversation feels natural. Streaming the LLM directly into a clause buffer avoids waiting 1.5s for full paragraphs while preserving natural TTS prosody. For slow CRM/ERP tool lookups (>800ms), trigger lightweight backchannel/filler acknowledgments ("Let me pull up your reservation...") or start speculative draft generation early:

```python
import re
from typing import Iterator

def stream_voice_chunks(tokens: Iterator[str], min_chars: int = 22) -> Iterator[str]:
    buf = ""
    for tok in tokens:
        buf += tok
        if len(buf) >= min_chars and re.search(r"[.!?,
]\s*$", buf):
            yield buf.strip()
            buf = ""
    if buf.strip():
        yield buf.strip()

```

## 03 Voice-First System Prompts, Structured Inputs, Confirm/Correct & State

  - **Voice Prompt Rules:** Strictly prohibit Markdown bullets, emojis, asterisks, URLs, and multi-paragraph monologues. Keep turns to 1–2 crisp spoken sentences ending in a clear single question.

  - **Structured Inputs & Confirm/Correct:** Repeat ambiguous alphanumerics (confirmation codes, dates, emails) naturally ("Just to confirm, that was Bravo-Four-Nine-Two, correct?") before committing mutating tool actions.

  - **Conversation State, Handoffs & Call Ending:** Maintain explicit slot-filling state across long calls, hand off specialized intents (Billing vs Tech Support) cleanly via supervisor/agent swaps, and invoke an explicit `end_call()` tool once wrap-up confirms no remaining questions.

## 04 Hands-On Lab (`phase-07-voice-interviews/step-13b-tts-prompting-state/`)

Write `step13b_voice_pipeline.py` implementing a latency budget profiler (calculating TTFA across STT + LLM + clause-chunked TTS), voice prompt output sanitizer (stripping Markdown/URLs), and slot-confirmation state machine.

## 05 Key Takeaways

- Optimize Time-to-First-Audio aggressively via streaming STT, fast SLM/LPU LLM decode, sentence chunking, and streaming TTS.
- Voice prompts must output concise spoken prose with zero Markdown formatting.
- Explicit slot state and read-back confirmation eliminate silent transcription errors on phone numbers, dates, and addresses.

## 06 Included GitHub Lesson Pages & Videos (15)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How do you build a latency budget for a voice AI agent?](https://outcomeschool.com/blog/voice-agent-latency-budget) | Lesson Article |
| 02 | [How does the voice-to-voice latency of a voice agent get measured?](https://outcomeschool.com/blog/voice-to-voice-latency) | Lesson Article |
| 03 | [Why does the time-to-first-audio matter more than total response time?](https://outcomeschool.com/blog/time-to-first-audio) | Lesson Article |
| 04 | [How does sentence chunking feed LLM output into TTS faster?](https://outcomeschool.com/blog/sentence-chunking-for-tts) | Lesson Article |
| 05 | [How does a TTS model start speaking before the full sentence arrives?](https://outcomeschool.com/blog/streaming-tts) | Lesson Article |
| 06 | [How does speculative LLM generation start replying before the user finishes?](https://outcomeschool.com/blog/speculative-generation-in-voice-agents) | Lesson Article |
| 07 | [How do filler phrases hide latency in a voice agent?](https://outcomeschool.com/blog/filler-phrases-in-voice-agents) | Lesson Article |
| 08 | [How does a voice agent hide the delay of a slow tool call?](https://outcomeschool.com/blog/slow-tool-calls-in-voice-agents) | Lesson Article |
| 09 | [How do you write a system prompt for a voice agent, not a chat bot?](https://outcomeschool.com/blog/voice-agent-system-prompt) | Lesson Article |
| 10 | [How does function calling work in a voice AI agent?](https://outcomeschool.com/blog/function-calling-in-voice-agents) | Lesson Article |
| 11 | [How does a voice agent handle structured inputs like dates, numbers, and addresses?](https://outcomeschool.com/blog/structured-inputs-in-voice-agents) | Lesson Article |
| 12 | [How does a voice agent confirm and correct misheard information?](https://outcomeschool.com/blog/confirm-and-correct-in-voice-agents) | Lesson Article |
| 13 | [How does a voice agent manage conversation state across a long call?](https://outcomeschool.com/blog/conversation-state-in-voice-agents) | Lesson Article |
| 14 | [How do multi-agent handoffs work in a voice AI system?](https://outcomeschool.com/blog/multi-agent-handoffs-in-voice-ai) | Lesson Article |
| 15 | [How does a voice agent decide when to end the call?](https://outcomeschool.com/blog/call-ending-in-voice-agents) | Lesson Article |
