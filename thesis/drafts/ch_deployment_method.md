# On-device deployment: method

*Draft, 1 October 2026. Numbers are from `deploy/reference/` and the two READMEs. Still to add: on-watch latency, memory and battery (waiting for the Galaxy Watch 4), and the CPU type Wear OS uses on it.*

## Aim and constraints

The research phases showed that a learned stopping policy can decide a verification attempt after 1.16 s of audio on average, against 1.50 s for the best hand-tuned rule, at the same accuracy. The deployment phase asks whether that result survives the move from a desktop Python pipeline to a smartwatch. The target is a Samsung Galaxy Watch 4. The constraints agreed with the supervisors were: the app is written in Java, everything runs on the device with no server, and the model file shipped to the watch must be 60 MB or less. Own-voice data is for a private demonstration only and is kept apart from the LibriSpeech results.

## Pipeline on the device

One verification attempt runs as follows. The microphone is read one second at a time (16 kHz, mono, 16-bit). Each second is checked for speech. A second with speech goes through the encoder, which returns a 192-dimensional, unit-length embedding, and its cosine similarity with the enrolled template becomes that second's score. From the scores so far the app builds the same four-number observation the policy was trained on: the running mean, the latest score, the standard deviation (dividing by n, and exactly 0 after one second) and the number of seconds heard divided by five. The exported policy network returns three logits, and the largest one picks the action: accept, reject, or listen to one more second. After five seconds without a decision the attempt fails closed and is rejected, as in the training environment.

The hand-tuned hysteresis rule runs next to the policy on the same audio, for comparison only. Its three constants (lo 0.1683, hi 0.3447, final 0.2482) were tuned on the training speakers during the research phase but never saved, so they were re-tuned with the same code on the same score tables. The re-tuned rule reproduces the published held-out result exactly: 98.67% balanced accuracy, 2.67% FAR and 1.50 s of audio.

## Exporting the encoder

The first question was where the mel filterbank should live. It could be exported inside the model, so the app hands over raw audio, or reimplemented in Java in front of an exported encoder. Reimplementing it would have meant matching three details a port easily gets wrong: the periodic Hamming window, the centred zero padding of the STFT, and the 80 dB dynamic-range clamp (`deploy/FEATURES.md`). So the first option was tried first, and it worked.

ECAPA-TDNN was exported to ONNX with PyTorch's dynamo exporter at opset 18, filterbank included. The older TorchScript exporter cannot express the model at all, because SpeechBrain computes the STFT as a complex tensor. SpeechBrain's input normalisation module keeps running state and branches on its arguments, which does not export cleanly. It was replaced by the arithmetic it actually performs here, subtracting each mel bin's mean over time, and the replacement was checked against the original module on every run (difference 0.0). The shipped graph takes one waveform of 0.5 to 12 s, so the same file embeds one-second verification chunks and five-second enrolment samples. ONNX Runtime on Android runs its native STFT operator, which had been the main technical risk.

## Checking that nothing changed

Each step was checked against the step before it, not assumed:

- **Export against PyTorch:** on 20 held-out LibriSpeech clips, as one-second chunks and as five-second clips, the worst cosine between the ONNX and PyTorch embeddings was 0.9999991.
- **Policy export:** the exported policy picked the same action as Stable-Baselines3 on 100,000 observations, for all three seeds.
- **Android against Python:** ten held-out reference clips run through the full Java pipeline on the emulator. Every embedding matched Python at cosine 1.000000, and the policy and the hand-tuned rule both reached the same decision after the same number of seconds on every clip.
- **The policy input:** the observation is where a port most easily goes wrong without anyone noticing. 200 random score sequences were stepped through the research training environment, and the Java code reproduces all 617 resulting observations to within 1e-6. Changing the standard deviation to divide by n minus 1 makes this test fail, so it does guard that mistake.

## Enrolment and privacy

Enrolment records five-second samples, each reading two Harvard sentences, with at least 3 and at most 10 samples. The app prompts for variety between samples (another room, distance or time of day) and stores a note of the condition with each one. The template is the mean of the sample embeddings, scaled back to unit length, as in the research. The individual embeddings are kept too, so templates built from different subsets can be compared.

Voice data is encrypted with AES-256-GCM under a key held in the Android Keystore, so the key never leaves the Keystore and a copied file is unreadable. No audio is stored unless a debug setting is switched on. Deleting voice data removes the samples, any debug audio and the key itself. Tests confirm that the stored file contains neither the embedding values nor the condition text in readable form.

## The speech check

The encoder turns any audio into an embedding, silence included, and the research never had to care because every LibriSpeech clip contains speech. On the device it mattered straight away. An early enrolment recorded mostly in silence produced a template that a silent verification matched with a score of 0.52, so silence was accepted.

The app now measures each 20 ms frame's loudness and counts it as sound above -45 dBFS. An enrolment sample needs 35% of its frames active or it is refused and not saved. During verification a second with under 30% active frames is skipped: it is never embedded or shown to the policy, and five seconds without speech is a reject. The thresholds come from measurements with the emulator's host microphone: true silence at about -92 dBFS, a distant voice at about -55, reading aloud close to the microphone at about -25. On LibriSpeech the verification rule would skip 2.75% of the 8,000 one-second chunks, nearly all of them pauses between sentences. The 35% enrolment threshold replaced an initial 50%, which refused two clearly spoken live samples (46% and 49% active).

## Platform and build

The app is Java, uses ONNX Runtime 1.30.0 (the same version as the desktop, the full package because reduced builds may omit STFT), and is split into three modules: a shared library with all the logic, screens and tests; the phone app; and the Wear OS app, which has round-screen layouts and otherwise runs identical code. The watch app is built separately for each CPU type. Release sizes are 86.0 MB for 64-bit ARM and 76.3 MB for 32-bit ARM. The model inside is 46.5 MB (see the compression section). Most of the rest is ONNX Runtime's native library.

## Test environment and its limits

Development used the Wear OS 5 emulator (API 34, x86_64). On the development machine the emulator may use at most 3.3 GB of RAM. The Android 14 phone emulator could not stay under that limit (it reached 3.36 GB within a minute), because the emulator enforces a minimum guest memory for API 34 images, so the watch emulator was used throughout. It ran headless with a watchdog that stops it above 3.25 GB.

Two emulator effects matter when reading the live results. First, the emulator delivers host-microphone audio 2 to 3 seconds late. Early live tests failed because cue tones landed inside recordings and speech arrived after the window closed. Recording with continuous speech and no cues inside the window fixed it: samples went from 35-52% speech to 80-86%, and matched each other at 0.65 to 0.79. Second, performance on an x86_64 emulator says little about a watch. On the emulator, loading the models took 1.1 to 1.5 s in the parity tests but 2.2 to 3.7 s in the app, and once 47 s while the host PC was short of memory. Embedding one second of audio took 137 ms on average, and the app's resident memory peaked at 465 MB. These are placeholders until the same measurements are made on the Galaxy Watch 4.

With the developer's own voice on the emulator, a live verification was accepted after one second (score 0.491, and the hand-tuned rule agreed), and five seconds of silence was rejected by both.
