# Section 0 — Preservation inventory

Recorded at start of recovery branch.

- Base commit: `c2172d217e362bed0a76f4454acba4f2c3207683`
- Branch: `recovery/e2e-20261212`
- Host: Linux, 7.0T root filesystem, 281G free (96% used at start)
- Approved GPU: index 0, UUID `GPU-96b18ccc-7894-5e31-0ad6-a74b5b79ac28`, H100 NVL, 95,830 MiB
- GPU 1 was not used or allocated.
- Current image: `sha256:38a54f70545187d99a1d33145aa0e026c3933f0ac25cf44ca1939766dab7be45`
- Historical study image: `sha256:13aacafccec2b64f386ad661e084c089b3cac2631b239ca7bc5f6fa6ff9a5617`
- Original image by ID is retained locally.
- No VOC experiment process was running at pause/start.
- Unrelated `aura-v2-*` containers were left untouched.

## Preserved studies

| Study | Size | Status |
|---|---:|---|
| `study-d7cb97256544f7018e43` | 95M | provisional historical; metadata overwrite documented |
| `study-0ba4f0ea665f4eb300d1` | 95M | historical synthetic reference; frozen from `761403c`, reported at `f6dc89d` |
| `study-0e8056a6aec19667bca8` | 95M | earlier corrected freeze; retained |
| `study-28bb4ee4637f9458c7e3` | 39M | retained |
| `study-43a775d35432df9e0ec9` | 39M | retained |
| `study-d3d9c74ffd754f0a2299` | 39M | retained |
| `study-68b55a0ec461da283d6b` | 608K | frozen 1,500-world plan from `85531e4`; **no primary runs** |

## Locks and configuration hashes

```
6be75b33d2743c67f2f6f0eb9ffbcdc53ebf77495ebb73ef019701d2f765b29b locks/image.json
3b7cbcd1c6ae4aafa6d89f3715ec0e1675137812b1e16033968152c9893370a5 locks/python.lock.json
e0dbb26ee7fd568f5bfd803a8dd22865ee4fe2f95f4e20d7d3d43836915ae850 locks/sources.lock
3b4d56a0df65c20deb6f9ba58edc8d0230e51c567fa51ca687896da937270248 configs/confirmatory.yaml
cfd6644a7e4403120fe8af4f8899bbbe0a024bdf913a2dbdfdd25828bec69a72 configs/followup_primary.yaml
```

## Uncommitted material preserved

- `VOC_End_to_End_Recovery_Spec.md` retained and committed on this branch.
- `main (7).tex` retained untouched.
e25ed888514ca2f75bbfdbf02964809d8ba81b8d0b9627278e9bc2a63dabc99e  VOC_End_to_End_Recovery_Spec.md
e11d52e5d68868bf7a90067235931d5dac51de0243412dd2fc721859ed40ff7b  main (7).tex
