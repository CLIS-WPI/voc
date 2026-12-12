# Sionna / Aerial / NeuralMTI Validation Report

## Host Sionna RT execution — PASS

Executed on the approved GPU 0 only (`CUDA_VISIBLE_DEVICES=0`), using the
unmodified upstream `simple_reflector` scene and Sionna RT 1.2.1 / Mitsuba 3.7.1.

Observed:

- GPU: NVIDIA H100 NVL, UUID `GPU-96b18ccc-...`
- LOS delay: 13.342563 ns (expected 4 m / c = 13.342563 ns)
- Reflected path: 14.917440 ns
- Moving-transmitter Doppler: 11.674745 Hz; reflected 10.442191 Hz
- Expected sign/magnitude near \(f_c v/c = 11.67\) Hz
- Path solver runtime: 0.030 s; both paths valid

This validates the host ray-tracing path and static/moving delay-Doppler sign.

## Versioned physical-layer image — PARTIAL

Built `isaclab-phy:1.0.0` from the existing image with:

- `torch 2.13.0+cu130`
- `sionna 2.2.0`, `sionna-rt 2.2.0`
- `mitsuba 3.9.1`, `drjit 1.5.0`
- NVIDIA Aerial ISAC SDK 1.1.0 (source from upstream `v1.1.0`/main)

Image digest: `sha256:99c0fffe6905fdc021049dbe8d5e7ca74ba7d64503f6f79b5148e87d95c8228e`.

Import checks pass:
`torch`, `sionna`, `sionna.rt`, `mitsuba`, `drjit`,
`aerial_isac.sensing`, `aerial_isac.pipeline`.

GPU ray tracing in the container **fails** with
`jit_optix_api_init(): libnvoptix.so.1 could not be loaded` and, when the host
OptiX library is mounted, `DEVICECTX Error initializing RTX library` /
`OPTIX_ERROR_UNKNOWN`. Host Sionna RT succeeds. The container OptiX/driver
integration is therefore unresolved; no container ray-tracing result is claimed.

## Aerial measured IQ — BLOCKED

- Full IQ traces for runs 002/008 are not present; only metadata/targets are.
- The SDK imports, but no labeled IQ capture or background capture is available for
  reference replay.
- No measured replay or OTA claim is made.

## NeuralMTI — BLOCKED

Package/model and input contract are absent; no conventional-vs-neural result is
claimed. Conventional analytic processing remains the only executed path.

## Status

- Host Sionna RT reference: PASS.
- Versioned image imports: PASS.
- Container RT execution: BLOCKED (OptiX/driver).
- Aerial IQ replay: BLOCKED (missing authorized IQ).
- NeuralMTI: BLOCKED.
- No synthetic result is relabeled as measured.

## Controlled compatibility matrix

| Runtime | OptiX/library exposure | RT result |
|---|---|---|
| Host Python environment | host driver + OptiX visible | **PASS** |
| Container, Sionna 1.2.1 / Mitsuba 3.7.1 / Dr.Jit 1.2.0 | host `/usr/lib/x86_64-linux-gnu` and `libnvoptix.so.1` mounted | **PASS** |
| Container, Sionna 2.2.0 / Mitsuba 3.9.1 / Dr.Jit 1.5.0 | host OptiX library mounted | **FAIL** (`OPTIX_ERROR_UNKNOWN`) |

Working isolated image: `isaclab-phy-host:1.0.0`,
`sha256:c296a9d979a943d3474d49eedbb27a00462298084170eb831e81174061d16488`.
It requires the host OptiX/driver libraries to be mounted read-only at
`/hostlibs` and `DRJIT_LIBOPTIX_PATH=/hostlibs/libnvoptix.so.1`. This is a
host-coupled OptiX dependency, not a fully self-contained image.

Observed in the isolated working container:

- torch `2.9.1+cu128`, Sionna `1.2.1`, Mitsuba `3.7.1`, Dr.Jit `1.2.0`
- GPU `NVIDIA H100 NVL`, CUDA available
- LOS delay `1.3342563498497384e-08 s`
- reflected delay `1.491743972792392e-08 s`
- Doppler `11.674744606018066 Hz` and `10.442191123962402 Hz`
- both paths valid

The newer stack remains blocked for container OptiX even with the host libraries.
