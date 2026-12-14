# VantaSight

## Offline FPS Gameplay Analytics Research Prototype

Can a computer-vision model tell the difference between an in-game opponent, a first-person arm, and a streamer webcam?

That question is behind **VantaSight**, an offline research prototype I’m building to analyze recorded Valorant footage.

The first experiments showed why this problem is harder than drawing boxes around people. A general-purpose person detector can find an opponent in one frame, mistake a weapon or arm for a person in another, and miss a small, distant character. A stream overlay can also contain a real person who is not part of the game scene. The model’s output is only a candidate; context and careful human review still matter.

So far, VantaSight can:

- Read recorded video metadata and extract selected frames.
- Run a baseline person-candidate detector and experimental body-region estimation.
- Associate detections across sampled frames with temporary track IDs.
- Measure geometric distance from a crosshair reference and export analysis reports.
- Compare outputs with screenshot labels while preserving whether labels were manually reviewed.
- Prepare a blank, offline review gallery so video labels are added only through explicit human review.

The evidence is still early. The screenshot pilot contains only two labeled images. A 12-frame video set has local assistant visual suggestions, but none has been confirmed by a human reviewer; an exploratory detector run on those provisional suggestions is not an accuracy benchmark. I’m not claiming validated enemy detection, reliable tracking, headshot accuracy, or aim-performance results. The next meaningful milestone is a manually reviewed video sample, including frames with no visible opponent and small, distant opponents, followed by measured false positives and missed detections.

VantaSight analyzes recorded footage offline. It does not read game memory, control the game, move the mouse, fire, or provide live gameplay assistance.

I’m building this as a learning and evaluation project: make the model’s mistakes visible, record the limits, and measure performance against human-reviewed examples before making stronger claims.

What would you include in a fair evaluation of computer vision on gameplay footage?

#ComputerVision #OpenSource #MachineLearning #GameAnalytics #Python #Valorant

## Suggested images

1. **Best primary image:** a two-panel comparison using `docs/assets/ss-1_candidate_preview.jpg` and `docs/assets/ss-2_candidate_preview.jpg`. Caption the panels “Candidate overlaps an in-world opponent” and “False candidate overlaps a first-person arm/weapon.” Add a small note that this is a two-image pilot, not an accuracy claim.
2. **Optional:** a dashboard screenshot with the VantaSight title and sampling metadata visible. Blur player names, match identifiers, and account details before sharing.
3. **Optional:** a screenshot of the blank review gallery showing the manual review controls and pending status. Describe it as a review tool, not as completed video annotations.

Before posting, inspect every image for player names, match details, account identifiers, and any private information. Do not attach a full gameplay video unless you want that entire recording to be public. The tracked preview assets already hide the webcam inset in the video example; keep that treatment if you create another public screenshot.
