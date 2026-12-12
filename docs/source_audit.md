# Source audit

Generated 2026-12-12T02:30:49Z.

| id | license | decision | evidence class | local |
|---|---|---|---|---|
| nvidia_srs_iq | CC-BY-4.0 | accepted for OTA_REPLAY measurement branch; selected runs only | OTA_REPLAY |  |
| robocup_rosbag | see article | excluded: not fetched in this environment | SYNTHETIC |  |
| sawyer | see record | excluded: no verified independent movement labels or clock alignment | SYNTHETIC |  |
| navbot25 | see article | excluded: no verified PCAP/clock domain inventory in this environment | SYNTHETIC |  |
| ur10e | see dataset | excluded: not needed for robot proxy calibration at this stage | SYNTHETIC |  |
| unsw_iotraffic | see terms | excluded: physical prediction metrics are prohibited | TRAFFIC_ONLY |  |
| mdsense_baseline | MIT | accepted: preserved read-only at recorded commit | SYNTHETIC | vendor/mdsense |

## NVIDIA SRS IQ manifest

```json
{
  "timestamp_utc": "2026-12-12T02:30:49Z",
  "dataset": "nvidia/aerial-isac-srs-iq"
}
```
