_Forward Deployed Engineer · Phase 7 · Step 13C_

  # 7.3 Step 13C: Voice Speech Clarity & PSTN Telephony (Pronunciation, Keyword Boosting, SIP/RTP, DTMF, AMD & Outbound)

  > Deploy Voice AI onto real enterprise phone trunks: pronunciation dictionaries, ASR keyword boosting, accents/noise, mid-call language switching, SIP/RTP, DTMF, voicemail detection, outbound calling & warm transfers.

  

  
  

## 01 Learning Objectives

- Fix brand/acronym TTS mispronunciations with phoneme/IPA pronunciation dictionaries and boost domain vocabulary recall in ASR.
- Support noisy real-world PSTN environments, diverse accents, and seamless mid-call language detection &amp; switching.
- Connect Voice Agents to enterprise SBC/PBX lines via SIP signaling, RTP PCMU/Opus audio, PCI-safe DTMF keypad capture, Answering Machine Detection (AMD), outbound dialing, and context-preserving warm human transfer.

## 02 Speech Clarity: Pronunciation Dictionaries, Keyword Boosting & Language Switching

  - **TTS Pronunciation Dictionaries:** Map company names, SKUs, and medical/fintech terms (e.g., `Triple5` → phonemic alias) prior to synthesis so TTS speaks brand names accurately every time.

  - **ASR Keyword Boosting (Biasing):** Supply domain lexicon hints (product SKUs, doctor names, regional cities) with boost weights to streaming ASR so narrowband 8kHz phone audio doesn't mangle proper nouns.

  - **Accents, Noise & Language Switching:** Pair noise suppression filters with dynamic confidence-gated language detection that switches TTS voice + prompt locale cleanly mid-call when a customer responds in Spanish, Hindi, or French.

## 03 Enterprise Telephony: SIP, RTP, DTMF, AMD, Outbound & Warm Transfer

| Telephony Layer | Engineering Mechanism | FDE Production Requirement |
| --- | --- | --- |
| SIP Signaling | Text control protocol (INVITE, 200 OK, REFER, BYE) | Authenticate SIP trunks (TLS/SRTP), preserve custom caller metadata headers |
| RTP Audio Streams | UDP media packets carrying 8kHz G.711 PCMU/PCMA or 16–48kHz Opus | Resample 8kHz PSTN ↔ 16/24kHz AI models cleanly; manage jitter buffers |
| DTMF Capture | RFC 2833 / SIP INFO keypad tone events | Collect SSNs, PINs, or card numbers bypassing LLM text transcripts for PCI scope |
| AMD / Voicemail Detection | Detects answering-machine cadence vs live "Hello?" + beep wait | Avoid speaking an entire outbound pitch into a voicemail greeting |
| Warm Call Transfer | SIP REFER or conference bridge passing structured CRM whisper note | Human agent sees summary + transcript before customer repeats anything |

```python
def normalize_for_tts(text: str, pron_dict: dict[str, str]) -> str:
    out = text
    for term, phonetic in pron_dict.items():
        out = out.replace(term, phonetic)
    return out

```

## 04 Hands-On Lab (`phase-07-voice-interviews/step-13c-telephony-pronunciation-asr/`)

Implement `step13c_telephony_bridge.py` combining a phoneme pronunciation normalizer, ASR domain-term matcher, RFC-2833 DTMF PCI-redaction buffer, Answering Machine cadence classifier, and SIP warm-transfer handoff payload generator.

## 05 Key Takeaways

- Combine TTS pronunciation dictionaries with ASR keyword boosting for instant domain accuracy gains without fine-tuning.
- 8kHz narrowband PSTN telephony requires clean resampling, PCI-safe DTMF capture, and robust AMD on outbound calls.
- Warm transfers with CRM summary context preserve customer trust during escalations.

## 06 Included GitHub Lesson Pages & Videos (10)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How do pronunciation dictionaries fix how TTS says names and brands?](https://outcomeschool.com/blog/pronunciation-dictionaries-for-tts) | Lesson Article |
| 02 | [How does keyword boosting help ASR recognize domain words?](https://outcomeschool.com/blog/keyword-boosting-in-asr) | Lesson Article |
| 03 | [How does a voice agent handle accents and noisy environments?](https://outcomeschool.com/blog/accents-and-noise-in-voice-agents) | Lesson Article |
| 04 | [How does a voice agent detect and switch the user's language mid-call?](https://outcomeschool.com/blog/language-switching-in-voice-agents) | Lesson Article |
| 05 | [How does a voice AI agent answer a phone call?](https://outcomeschool.com/blog/phone-calls-in-voice-agents) | Lesson Article |
| 06 | [How do SIP and RTP carry a phone call to a voice agent?](https://outcomeschool.com/blog/sip-and-rtp) | Lesson Article |
| 07 | [How does DTMF keypad input work in a voice agent?](https://outcomeschool.com/blog/dtmf-in-voice-agents) | Lesson Article |
| 08 | [How does voicemail and answering machine detection work?](https://outcomeschool.com/blog/answering-machine-detection) | Lesson Article |
| 09 | [How does an outbound calling voice agent work?](https://outcomeschool.com/blog/outbound-calling-voice-agent) | Lesson Article |
| 10 | [How does a voice agent transfer a call to a human with context?](https://outcomeschool.com/blog/call-transfer-with-context) | Lesson Article |
