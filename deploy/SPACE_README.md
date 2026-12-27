---
title: Speechably
emoji: 🎤
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Speech coach that checks whether your tone matches your words
---

# Speechably

Upload a recording of yourself speaking. Speechably transcribes it, scores **how your voice sounds**
(WavLM, audio only) and **what your words say** (a text-only model) separately, and flags the
moments where the two disagree. The tone labels are experimental: they were tested on acted
voices and have not been shown to help with everyday speech.

No API key is needed: transcription, voice and words run on open models. Add your own Gemini key
for richer coaching text and the coach chat.

Source, benchmarks and method: https://github.com/connorlabianco/Speechably
