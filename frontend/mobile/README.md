# SkinWatch Mobile (React Native)

Planned Expo app features:
- Accessibility-first UI (large fonts, high contrast, haptic confirmations).
- Capture photo (expo-camera) + voice note (expo-av) + symptom form.
- Chat UI for triage responses, caregiver handoff button, notifications.

Setup (placeholder):
```bash
npx create-expo-app skinwatch-mobile
```
Wire API base URL via `.env` and reuse JWT tokens from `/auth/device` route.
