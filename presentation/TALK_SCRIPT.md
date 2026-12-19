# Talk script (6:25 planned + ~3 min Q&A)

Keys in deck.html: ←/→ slides, N notes, T timer, R reset timer. Rehearse at 7:00.

## 1. Faster MRI Without Reference Images: How Much Supervision Do We Really Need?  (15 s)
Hi, I'm Zuzanna. My project is about making MRI scans faster by reconstructing images from less data, and asking how little supervision a deep-learning reconstruction really needs.

## 2. MRI scans are slow, so we measure fewer lines and reconstruct the rest  (30 s)
MRI gives excellent soft-tissue contrast without ionizing radiation, but it is slow. Patients have to lie still, motion blurs the images, and scanner time is expensive and limited. The scanner measures the image line by line. Top: the full scan fills all 320 lines. Bottom: at four-times acceleration we measure a quarter of the lines, so the scan is four times shorter. The catch is that the image from the missing lines is wrong, and the rest of this talk is about fixing that.

## 3. The scanner measures spatial frequencies (k-space), not pixels  (25 s)
To see why, you need one concept. The scanner does not measure pixels, it measures spatial frequencies of the image, called k-space. If I keep only the centre of k-space, I get a smooth, blurry image with the overall contrast. If I keep only the outer part, I get just the edges and fine detail. You need both to get the full picture, and the image is the inverse Fourier transform of everything measured.

## 4. Skipping lines makes the image fold onto itself, so we must add prior knowledge of brains  (35 s)
Here is the measurement model, using real data from the fastMRI brain dataset. A true image is seen by each receive coil with its own sensitivity, then Fourier transformed, then we keep only every fourth line. What we observe is that last undersampled k-space, and we have to recover the first image. If we just inverse transform it, we get the aliased image on the right: ghosts of the brain folded on itself, worse as acceleration grows. Because we have fewer measurements than unknowns, many images are consistent with the data, so we need a prior about what brain images look like. The many coils help, since each gives a different view.

## 5. Four families of methods need less and less training data, but were rarely compared fairly  (40 s)
Four families of approaches. Compressed sensing, in 2007, used a hand-made prior: brain images are sparse in a wavelet basis. It needs no training data but is slow and gives blocky images. From 2018, deep networks learned the prior from many fully sampled scans. They are the most accurate, but they need fully sampled reference images, which are hard to get for many clinical settings. Self-supervised methods like SSDU, in 2020, train on undersampled data only by hiding part of it and predicting it. Zero-shot, in 2021, goes further and trains a fresh network on a single scan. The thumbnails are my own reconstructions at eight-times acceleration. The gap I address: these are usually evaluated in different papers with different networks, and the recent benchmark SSIBench excludes per-scan methods by design.

## 6. I ask how much accuracy is lost when the same network gets less supervision  (30 s)
So my question: if I hold the network fixed and only change how it is trained, how much accuracy do I lose as I remove supervision? And does that hold when the test data differs from training, for example a new contrast the model never saw, or a different sampling pattern? I used 50 volumes from the fastMRI brain dataset: 30 for training, 8 for validation, 6 for testing, and 6 FLAIR volumes held out entirely for the new-contrast test. I measure image quality with PSNR and SSIM and the time per scan.

## 7. One network that always respects the measured data is trained three different ways  (25 s)
The shared network is an unrolled model. It alternates a small CNN, which acts as a learned prior, with a data-consistency step that enforces the measured k-space exactly. The animation shows a real reconstruction improving iteration by iteration for the supervised and the self-supervised models. The same architecture is trained three ways: against the true image, against held-out k-space, or from scratch on a single scan.

## 8. Self-supervised methods learn by hiding part of the measured data and predicting it  (40 s)
How do you train without a reference? SSDU splits the samples we actually measured into two sets. The network sees the blue set and is scored on how well it predicts the orange, hidden set. No ground-truth image ever appears. The split is redrawn every iteration. Zero-shot goes one step further: no dataset at all. For one scan, a fresh network is trained from scratch on that scan's own samples, using a third held-out set to decide when to stop. On the right you can see this happening: the image sharpens over the epochs, and the plot shows the training and validation loss. The truth is shown only to report the dB, never used for training.

## 9. At 8× acceleration, methods trained without references are sharper than compressed sensing  (40 s)
Here is one slice at eight-times acceleration. Zero-filled is full of aliasing. Compressed sensing is smoother but blocky, from the wavelet prior. SSDU, trained with no reference images, is noticeably sharper. Zero-shot, trained only on this one scan, looks similar on this slice and is slightly higher in dB, 27.7 against 27.3. The supervised model, which saw reference images, is the best at 29.8. The averages over six volumes come next. The bottom row shows the error: brighter is worse. The dB numbers are for this single slice; the averages follow.

## 10. The same ranking holds on every slice through the brain  (10 s)
Same comparison through the whole brain volume. The ordering holds across slices, and the hardest region for every method is the back of the head, where coil sensitivity is weakest.

## 11. Supervised is best, but zero-shot is the best method without references in every condition  (40 s)
Averages over six held-out volumes. Two things to take from this. First, the ordering is stable. Supervised is best, but zero-shot, which uses no training data at all, is the best of the methods that need no reference images in every condition, and at eight-times acceleration it is within about a fifth of a dB of supervised on the training contrast and on random masks. The gap is larger for Gaussian masks, half a dB, and for the new contrast, nearly a dB. Second, a new contrast, FLAIR, which the models never saw in training, costs methods up to three dB, while supervised stayed the best method in every condition. Caveats: six volumes, one seed, and a small network.

## 12. Zero-shot costs about 70 seconds per scan, roughly 370 times slower than a trained network  (25 s)
The catch for zero-shot is time. The trained networks reconstruct a volume in a fraction of a second. Compressed sensing takes about a second. Zero-shot has to train a network for every scan: about seventy seconds on a GPU, plus about fifteen seconds of preparation. So it removes the need for any dataset, but it is roughly three hundred and seventy times slower than a trained network, which takes about a fifth of a second. These are clean timings, with warm-up and GPU synchronisation, on the training contrast only.

## 13. Removing references costs 1.5–2.7 dB at 4×, but zero-shot nearly closes the gap at 8×  (30 s)
To sum up. With the network held fixed, taking away supervision costs one and a half to two and a half dB at four-times acceleration, but under a dB at eight-times. Self-supervised training with no reference images beats classical compressed sensing on the training contrast, and zero-shot, which needs nothing but the scan, nearly matches supervised at eight-times acceleration, at the price of about seventy seconds per scan. A new contrast hurts every method, by up to three dB, and the ranking holds. The limits are the small dataset and network and a single seed, so the gaps are indicative; next steps are a larger network and more volumes with confidence intervals. Thank you; I'm happy to take questions.

## Backup slides (not presented)
- Backup: references
- Backup: new-contrast example (AXFLAIR, 8×)
- Backup: zero-shot data split
- Backup: new-contrast volume scroll
