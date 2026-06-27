# Demo Script — record a 30-second GIF that gets stars

A great README GIF is the single highest-leverage thing for stars. This is the exact
sequence to record: it shows all three headline features (RAG policy answers, OTP-gated
live HRMS data, and a salary-slip PDF) in under 30 seconds.

---

## Before you record

1. **Two terminals running:**
   - Terminal 1: `python -m uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000`
   - Terminal 2: `ngrok http 8000`
2. `PUBLIC_BASE_URL` in `api/.env` set to the ngrok URL, bot restarted, Twilio webhook
   pointed at `<ngrok-url>/whatsapp`.
3. Your WhatsApp number set on an employee in `hrms/mock_hrms.py` and joined to the
   Twilio sandbox (`join <phrase>`).
4. Have **Terminal 1 visible** in a corner of the screen — the OTP code prints there in
   dev mode, and viewers love seeing the code arrive then get used.

**Recording tools:** ScreenToGif (Windows, free) or the built-in Xbox Game Bar
(`Win + G`). Record the phone via a mirroring app (scrcpy / Windows Phone Link) so the
GIF is crisp, or film the phone screen.

---

## The conversation to send (in order)

Send each line as a WhatsApp message to the bot. Expected replies are noted.

| # | You send | Bot replies | Shows off |
|---|----------|-------------|-----------|
| 1 | `Hi` | Greeting + a 4-item help menu | Friendly onboarding |
| 2 | `What is the maternity and paternity leave policy?` | Grounded answer **with a `Source:` line** | **RAG** over real HR docs |
| 3 | `How many paid leaves do I have left this month?` | 🔐 "I've sent a code to your registered email…" | **OTP security gate** |
| 4 | *(read the 6-digit code in Terminal 1)* e.g. `481920` | ✅ Verified + your live leave balance | **2FA + live HRMS data** |
| 5 | `Send my salary slip for May` | 🧾 message **+ a PDF attachment** | **PDF generation on WhatsApp** |

That's the whole story: *answers policy, proves identity, returns private data, generates
a document* — all inside WhatsApp.

---

## Tips for a GIF that converts

- **Keep it under 30s and loop-friendly.** Trim dead air between messages.
- **Show the OTP code appearing in Terminal 1**, then being typed on the phone — it makes
  the security feature legible in seconds.
- **End on the salary-slip PDF opening.** The PDF is the "wow" frame; freeze on it briefly.
- Aim for a final GIF **under ~10 MB** so GitHub renders it inline. Reduce frames/colors in
  ScreenToGif if it's too big; or host an `.mp4` and link a thumbnail.
- Save it as `assets/demo.gif`, then it's already referenced at the top of the README.

---

## Optional: a no-phone demo (terminal only)

If you can't screen-record a phone, record this instead — it runs the same flow locally
and prints every step (including the OTP):

```bash
python test_whatsapp_assistant.py
```

It simulates the full conversation — greeting → policy (RAG) → OTP challenge → wrong code
→ correct code → leave balance → salary-slip PDF → profile — and is a perfectly good
terminal-cast demo on its own.
