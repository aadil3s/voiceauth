# Noise robustness

*Draft, 1 October 2026. Numbers are from `results/tables/deploy_noise_eval.csv`, `deploy_noise_by_environment.csv` and `deploy/reference/noise_eval.json`. Still to add: the noise toolkit Sankar mentioned (name not yet confirmed), and Android's NoiseSuppressor on the real watch.*

## Question

A watch is used in kitchens, streets and cafes, not in the quiet rooms LibriSpeech was recorded in. This section measures how much noise hurts verification, and whether noise reduction in front of the encoder helps. It might not. Noise reduction also removes some of the fine spectral detail the encoder uses to tell speakers apart, so the outcome was reported either way.

## Options

Three options were available for this round:

- **None:** audio goes to the encoder as recorded.
- **Android's NoiseSuppressor:** a built-in audio effect, attached to the microphone session where the device provides it.
- **A filter written for the app:** a Wiener-style spectral gain, the same in Python and Java.

The toolkit suggested by the co-supervisor has not yet been identified, and RNNoise, the planned fallback, was left out with it.

The app's filter cuts audio into 32 ms frames overlapping by half and estimates the noise power at each frequency from the 20th percentile of that frequency's power over the segment. The percentile is scaled up to the mean it implies for noise, because a single frequency bin of noise has an exponentially distributed power, whose 20th percentile is only 0.22 of its mean. Without that correction the filter underestimated the noise by a factor of 4.5 and barely acted. Each frequency in each frame is multiplied by max(1 - noise/power, 0.1), so nothing is turned down by more than 20 dB. The filter keeps no state between one-second chunks and reconstructs its input exactly when every gain is 1. The Java version matches the Python version to within 1e-5 on four reference cases, including digital silence.

## Method

The Android NoiseSuppressor could not be included in the accuracy evaluation. It runs inside the audio system on live microphone input and cannot be given a recording. The other two options were evaluated on LibriSpeech.

Noise came from DEMAND, six environments, one per category: kitchen, office, cafeteria, street traffic, car and park (microphone channel 1, 16 kHz, five minutes each). Each test utterance was assigned one environment and a five-second stretch of it, fixed by a checksum of the file name, so every option and every noise level saw exactly the same noise. The noise was scaled to 20, 10 and 5 dB signal-to-noise ratio over the five seconds and added. Enrolment templates were left clean, on the assumption that people enrol somewhere quiet. With the filter on, templates were filtered too, as the app would do. The encoder was the shipped fp16 model, and the policy was evaluated on the same 3,200-episode held-out pool as before, without the speech check, so the numbers compare directly with the research phases.

## Results

| Filter | SNR | EER, 1 s | EER, 5 s | Balanced acc. | FAR | FRR | Audio |
|---|---|---|---|---|---|---|---|
| none | clean | 4.17% | 1.01% | 98.98% | 2.03% | 0.00% | 1.19 s |
| none | 20 dB | 4.33% | 1.00% | 98.82% | 1.87% | 0.50% | 1.16 s |
| none | 10 dB | 5.17% | 1.33% | 97.98% | 1.53% | 2.50% | 1.14 s |
| none | 5 dB | 6.49% | 1.80% | 95.45% | 1.60% | 7.50% | 1.13 s |
| filter | clean | 4.67% | 1.17% | 98.45% | 3.10% | 0.00% | 1.23 s |
| filter | 20 dB | 5.19% | 1.15% | 98.57% | 2.87% | 0.00% | 1.21 s |
| filter | 10 dB | 5.67% | 1.50% | 98.33% | 2.33% | 1.00% | 1.17 s |
| filter | 5 dB | 6.67% | 1.94% | 95.53% | 1.93% | 7.00% | 1.17 s |

The clean row without the filter reproduces the compression evaluation exactly.

Noise mostly costs the genuine user. At 5 dB the policy rejects 7.5% of genuine attempts, while its false accept rate barely moves. The policy also uses slightly less audio in noise (1.13 s at 5 dB against 1.19 s clean), which suggests noisy scores push it to decide sooner rather than listen longer. That is worth a closer look.

The filter does not lower the EER at any noise level. It is slightly worse everywhere, by 0.1 to 0.9 points. At 10 dB it does raise the policy's balanced accuracy, from 97.98% to 98.33%, but by trading one error for the other: false rejects fall from 2.50% to 1.00% while false accepts rise from 1.53% to 2.33%. On clean speech it raises false accepts from 2.03% to 3.10% with nothing gained. For a lock, that is the wrong trade. Noise handling therefore stays off by default in the app.

By environment, cafeteria noise is the hardest (5-second EER 1.9% to 2.8% across noise levels), which fits its content: other people talking. Car and kitchen noise barely matter (under 0.4%). Each environment rests on about 100 genuine trials, so small differences between environments are within noise.

## Latency

The filter takes 1.0 ms per one-second chunk on the desktop, and 6.8 ms (90th percentile 12.7 ms) on the Wear OS emulator, about 4% on top of the encoder. A five-second enrolment sample takes 38.9 ms. Android's NoiseSuppressor processes audio inside the audio system before the app receives it, so an app cannot time it. It was not available on the emulator at all. Its availability, cost and effect can only be checked on the Galaxy Watch 4.

## Limitations

The noise was added digitally to clean recordings. That leaves out reverberation, and the Lombard effect (people raise their voices in noise), and the characteristics of the watch's own microphone. The per-environment figures are based on small samples. The filter is one simple design, and a stronger method might behave differently. What this evaluation does establish is that simple spectral noise reduction in front of a speaker encoder is not a free improvement, and can trade false rejects for false accepts.
