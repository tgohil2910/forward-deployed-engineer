_Forward Deployed Engineer · Phase 7 · Step 13A_

  # 7.1 Step 13A: Real-Time Voice AI Architecture (WebRTC vs WebSocket, Latency Budget & Turn-Taking / Barge-In)

  > Build the flagship FDE use case: architect sub-500ms conversational Voice AI agents over WebRTC/WebSocket with strict latency budgets, semantic turn-taking, and instant barge-in interruption.

  

  
  

## 01 Learning Objectives

- Break down the strict 500–800ms mouth-to-ear latency budget across Audio Transport, VAD, Streaming ASR, LLM TTFT, and Streaming TTS.
- Choose correctly between WebRTC (UDP, Opus, echo cancellation, edge SFU) and WebSockets (TCP backend-to-backend streams).
- Engineer natural Turn-Taking (Endpointing) and instant Barge-In interruption that cancels in-flight LLM &amp; TTS pipelines within &lt;100ms.

## 02 Why Voice AI Is the Ultimate FDE Stress Test

In text chat, a 2.5-second pause feels acceptable. In a phone conversation, a 1.5-second silence triggers awkward overlap (*"Hello? Are you still there?"*). Human conversational cadence targets **<500–700ms end-to-end turn latency**—forcing an FDE to optimize transport, ASR, LLM streaming, TTS synthesis, and cancellation simultaneously.

> **Diagram:** Real-Time Voice AI Mouth-to-Ear Latency Budget (~550ms Total Turnaround) (see visual diagram in LMS / Course Materials)

## 03 WebRTC vs. WebSockets for Voice Transport

| Dimension | WebRTC (Client  dict:
        cancelled_gen = None
        if self.state in (VoiceState.SPEAKING, VoiceState.THINKING):
            # Instant barge-in cancellation!
            cancelled_gen = self.active_generation_id
            self.active_generation_id += 1
        self.state = VoiceState.LISTENING
        return {"state": self.state.value, "cancelled_generation_id": cancelled_gen}

    def on_end_of_turn(self, semantic_complete: bool, silence_ms: int) -> dict:
        threshold = 280 if semantic_complete else 950
        if silence_ms >= threshold:
            self.state = VoiceState.THINKING
            self.active_generation_id += 1
            return {"triggered": True, "generation_id": self.active_generation_id}
        return {"triggered": False, "wait_more_ms": threshold - silence_ms}

```

## 05 Hands-On Lab (`phase-07-voice-interviews/step-13a-voice-architecture/`)

Write `step13a_voice_turn_sim.py` simulating jittery user pauses, mid-utterance thinking hesitations ("um, my account is..."), and urgent mid-playback barge-in interruptions, proving <100ms cancellation propagation and accurate cumulative mouth-to-ear latency budgeting.

## 06 Key Takeaways

- Use WebRTC on unreliable client networks to avoid TCP head-of-line blocking, and WebSockets for clean server-to-server media legs.
- Combine acoustic VAD with semantic turn-completion detection to stop interrupting callers mid-thought.
- Every voice agent needs monotonic generation IDs so barge-in kills stale LLM/TTS streams cleanly.

## 07 Included GitHub Lesson Pages & Videos (17)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [Design a Real-Time Voice AI Agent](https://outcomeschool.com/blog/design-a-real-time-voice-ai-agent) | Lesson Article |
| 02 | [Cascaded vs Speech-to-Speech: How to choose the right voice agent architecture?](https://outcomeschool.com/blog/cascaded-vs-speech-to-speech) | Lesson Article |
| 03 | [How do half-duplex and full-duplex voice agents differ?](https://outcomeschool.com/blog/half-duplex-vs-full-duplex-voice-agents) | Lesson Article |
| 04 | [How do WebRTC and WebSocket differ for voice AI agents?](https://outcomeschool.com/blog/webrtc-vs-websocket-for-voice-ai) | Lesson Article |
| 05 | [What is turn-taking in a voice AI agent?](https://outcomeschool.com/blog/what-is-turn-taking-in-a-voice-ai-agent) | Lesson Article |
| 06 | [How does endpointing decide when the user has finished speaking?](https://outcomeschool.com/blog/endpointing-in-voice-agents) | Lesson Article |
| 07 | [How do silence-based and model-based turn detection differ?](https://outcomeschool.com/blog/silence-vs-model-based-turn-detection) | Lesson Article |
| 08 | [How does dynamic endpointing adapt to how fast a user talks?](https://outcomeschool.com/blog/dynamic-endpointing) | Lesson Article |
| 09 | [Why does a voice agent cut people off mid-sentence?](https://outcomeschool.com/blog/voice-agents-cutting-users-off) | Lesson Article |
| 10 | [How does a voice agent handle long pauses when the user is thinking?](https://outcomeschool.com/blog/long-pauses-in-voice-agents) | Lesson Article |
| 11 | [How does a voice agent know a phone number or email is not finished yet?](https://outcomeschool.com/blog/unfinished-input-in-voice-agents) | Lesson Article |
| 12 | [What is barge-in in a voice AI agent?](https://outcomeschool.com/blog/what-is-barge-in-in-a-voice-ai-agent) | Lesson Article |
| 13 | [How does a voice agent tell a real interruption from a cough or background noise?](https://outcomeschool.com/blog/interruption-vs-background-noise) | Lesson Article |
| 14 | [What are backchannels, and why should "mm-hmm" not stop the agent?](https://outcomeschool.com/blog/backchannels-in-voice-agents) | Lesson Article |
| 15 | [How does a voice agent stop speaking instantly when interrupted?](https://outcomeschool.com/blog/stopping-speech-on-interruption) | Lesson Article |
| 16 | [How does a voice agent truncate its memory to only what the user actually heard?](https://outcomeschool.com/blog/truncating-context-on-interruption) | Lesson Article |
| 17 | [How does a voice agent recover from a false interruption?](https://outcomeschool.com/blog/false-interruption-recovery) | Lesson Article |
