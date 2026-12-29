# v0.1.0-beta release checklist

## Confirmed on the development PC (GTX 1060, Windows)

- [x] Text-to-Image, Image-to-Image, Inpainting and direct result transfer.
- [x] Automatic/manual masks, CPU mask preview and background replacement.
- [x] CPU scaling and native Real-ESRGAN 4x (Vulkan).
- [x] Photo adjustment preview, before/after, export and history deletion.
- [x] Presets, startup settings and theme switching.
- [x] Generation report and CSV/JSON/PDF export.
- [x] Header branding and report PDF logo.
- [x] Existing-environment checks and launcher.
- [x] Favicon cache workaround re-test on Windows.
- [x] SDXL representative generation after the progress-layout patch.
- [x] Repeat SDXL Text-to-Image, Image-to-Image and Inpainting after adding optional Large/Turbo models.
- [x] Generation Details layout verified on Windows after reopening a saved image.
- [ ] Large and Large Turbo: real download and generation on compatible BF16 GPU (experimental, non-blocking for beta).
- [ ] Prepare an uncached model via the new helper and generate an image.
- [ ] Fresh Windows virtual-environment install from the pinned snapshot.
- [ ] Optional Real-ESRGAN path test from a different project location.

## Before publishing

- [x] Previous Windows CPU regression run (16 tests passed).
- [x] Updated offline regression suite (18 tests passed in development environment, simulated model loading).
- [ ] Re-run CPU regression suite on Windows after adding Large/Turbo.
- [x] MIT license selected (Daniel Pozzoli).
- [ ] Create Git repository and inspect staged files for private data or credentials.
- [ ] Verify all six approved demonstration screenshots are present in docs/screenshots/ with the README filenames.
- [ ] Commit, push to GitHub and tag v0.1.0-beta after approval.

No model weights, executables, account tokens, personal images or generated
reports should be committed.
