# Video plan

Required length: 5–6 minutes, **never over 6:00**. Each person presents their own part.

**Course rule: the slides and the video must be made without AI.** This file is only a timing and content checklist; the team writes the script, makes the slides and records the video itself.

## Timeline

| Segment | Time | Must cover (course requirement) | Content checklist | Presenter | Visuals |
|---|---|---|---|---|---|
| 1. Application | 0:00–1:00 (1 min) | What the application does, the user, the use case | The problem (checking item photos during returns and inventory); the user; what the system outputs (category, reliability score, accept or review); one worked example | | Title slide; example photo with accept and review outcomes |
| 2. ML problem and approach | 1:00–3:30 (2–3 min) | ML problem, approach, example inputs and outputs, data collection, baseline and proposed approaches | Inputs and outputs; shared ResNet-18 classifier; baseline (top softmax probability) vs logistic regression vs small MLP; why reliability models train only on images the classifier did not see; training data (GroceryStoreDataset); team photo collection (conditions, label checking, development vs final split, unfamiliar items) | | System diagram (X7); example team photos in each condition; dataset counts (X1) |
| 3. Key results and conclusions | 3:30–5:15 (1–2 min) | Key results and conclusions | Risk–coverage curves; AURC comparison with approximate intervals (significance wording only if the project lead approves a test, A-21); results for known, grocery-unfamiliar and out-of-domain photos; whether the literal 95% / 80% target was met on all photos; one limitation | | R1, R2, R4, R5 |
| 4. Demo (optional) | 5:15–6:00 (up to 1 min) | Optional | A few photos run through the system: accepted, sent to review, an unfamiliar item | | Notebook or screen recording |

Times are a target; keep at least 15 seconds of margin under 6:00.

## Production checklist

- [ ] Presenters assigned to each segment
- [ ] Script written by each presenter for their segment
- [ ] Slides made by the team (no AI)
- [ ] Figures taken unchanged from the evaluation outputs
- [ ] No faces, screens, addresses or receipts in any photo shown
- [ ] Each segment recorded; total length checked (under 6:00)
- [ ] Audio clear; slides readable at normal playback size
- [ ] Final video uploaded; link or file included in the submission as the course requires
