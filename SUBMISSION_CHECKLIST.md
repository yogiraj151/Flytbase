# Submission Checklist

This checklist maps directly to the 4 fields in your assignment submission form (and the FlytBase assignment requirements).

---

## 1. `DEPLOYED ASSIGNMENT LINK` (Vercel)
> *Make sure "anyone with the link" can view.*

- [ ] Push this repository to GitHub (see Step 2 below).
- [ ] Go to [https://vercel.com/new](https://vercel.com/new) and sign in with GitHub.
- [ ] Import your `drone-security-agent` repository (Vercel automatically detects [vercel.json](file:///c:/flytebase/drone-security-agent/vercel.json), [api/index.py](file:///c:/flytebase/drone-security-agent/api/index.py), and [requirements.txt](file:///c:/flytebase/drone-security-agent/requirements.txt)).
- [ ] Click **Deploy** — verify the live dashboard loads and can run scenarios, frame search, and Agent Chat.
- [ ] Copy the deployed URL (e.g. `https://drone-security-agent.vercel.app`) and paste it into **DEPLOYED ASSIGNMENT LINK**.

---

## 2. `ASSIGNMENT SUBMISSION GIT REPO LINK`
> *Make sure "anyone with the link" can view.* *(Note: the assignment PDF also mentions creating a private repo and adding `assignments@flytbase.com` as a contributor — if the form requires "anyone with the link can view", either make the repo public or verify access with `assignments@flytbase.com`.)*

- [ ] Verify `git status` is clean and all code, tests, and `docs/` are committed.
- [ ] Create the repository on GitHub and push:
  ```powershell
  git remote add origin https://github.com/<your-username>/drone-security-agent.git
  git branch -M main
  git push -u origin main
  ```
- [ ] If keeping the repo private per the PDF, add `assignments@flytbase.com` as a collaborator under **Settings → Collaborators**.
- [ ] Paste the GitHub repository URL into **ASSIGNMENT SUBMISSION GIT REPO LINK**.

---

## 3. `ASSIGNMENT SUBMISSION DOCUMENTATION_LINK`
> *Make sure "anyone with the link" can view.*

- [ ] Review [docs/06_report.md](docs/06_report.md) and [docs/report.pdf](docs/report.pdf) (and add your personal notes to [docs/04_ai_usage_log.md](docs/04_ai_usage_log.md)).
- [ ] Upload `docs/report.pdf` (or a folder containing `report.pdf` + `docs/`) to **Google Drive**.
- [ ] Set sharing to **Anyone with the link → Viewer**.
- [ ] Paste the Google Drive link into **ASSIGNMENT SUBMISSION DOCUMENTATION_LINK**.

---

## 4. `ASSIGNMENT SUBMISSION DEMO VIDEO LINK`
> *Make sure "anyone with the link" can view.*

- [ ] Record your screen + **voiceover** following [docs/05_video_recording_guide.md](docs/05_video_recording_guide.md) (videos **must** include your voiceover).
- [ ] Upload the video(s) to **Google Drive** (or YouTube Unlisted / Loom).
- [ ] Set sharing to **Anyone with the link → Viewer**.
- [ ] Paste the video/folder link into **ASSIGNMENT SUBMISSION DEMO VIDEO LINK**.
