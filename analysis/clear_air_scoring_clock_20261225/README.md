# Clear Air: the scoring used the wrong clock for some recordings

Status: `FIXED`, 25 December 2026. Found by the automatic review of pull request 6. No picture the app shows has changed; this is about how it was scored.

1. `clear_air_validation.py` told every method that frames come 1/30 s apart, whatever the recording's own times. Now it uses the times decoded from the source, sends the test clip through the link at the source's own rate, and counts times that do not go forward (`times_mended`).
2. Two stretches of the same recording, or two files of the same name, wrote to the same file. Now every case has a name of its own, and asking for the same stretch twice is refused. `clear_air_evidence.py` had the same fault.

## What it did to published figures

- **Haze scores: nothing that shows, as far as it could be checked.** The 17 public clips of the last scoring, fetched again, all run at 30 frames a second, and `ranch` was made at 29.97. One case scored both ways: largest difference 0.005 dB. Not checked: `forest`, `houses` and `coast`, which are no longer at hand; they were cut without changing their rate.
- **Hover check: small differences.** The owner's recordings run at 15 frames a second. The same two stretches with the old and the new clock:

| | 1/30 s assumed | the recording's own times |
| --- | --- | --- |
| Skyline, shimmer untouched / steadied / not steadied | 0.53 / 0.54 / 1.28 | 0.57 / 0.56 / 1.39 |
| Skyline, small movers, share kept, nine of them | 0.77 / 0.95 / 0.87 / 0.43 / 1.01 / 0.92 / 0.78 / 0.99 / 1.01 | 0.86 / 0.99 / 0.92 / 0.68 / 1.01 / 0.95 / 0.60 / 0.99 / 1.00 |
| Cove, shimmer untouched / steadied / not steadied | 0.65 / 0.67 / 1.40 | 0.71 / 0.69 / 1.55 |
| Cove, small movers, share kept, nine of them | 0.46 / 0.78 / 0.54 / 0.51 / 0.84 / 0.87 / 0.83 / 1.01 / 1.00 | 0.63 / 0.83 / 0.61 / 0.75 / 0.79 / 0.90 / 0.79 / 1.01 / 1.01 |

The small movers of 3 x 3 to 6 x 6 pixels keep between 0.6 and 1.0 of their brightness in the steadied picture. The earlier receipts stay as they are. Their hover figures (`clear_air_20261224_65ba2cec`, `clear_air_20261224_3542200d`) were made with the old clock, on versions of these recordings without the other program's lines, so they do not compare one to one with this table.

## How

Processor only, Linux, Python 3.11.18, OpenCV 5.1.0. Same machine, same decoded input, old code from commit 0d25530.

    clear_air_validation.py --clear woods.mkv --air light --view wide --methods decoded,clear_air --frames 26 --samples 2 --hover skyline.mkv@16 --hover cove.mkv@10 --device cpu --output-dir <new directory>

| | SHA-256 |
| --- | --- |
| woods.mkv | `be4810722806d0056fde811f88745c49f94542120bb1f8cb0885506e853b32fc` |
| skyline.mkv | `8b097f3188fe4120aba21693dad793eba00e2cf5be16d2dbd0b3c6a689f1e990` |
| cove.mkv | `437b201374b8ff5713163eb218df647e2f31b1b4a13c236492389fdc9f4eca5f` |
| clear_air_atmosphere.py | `ec44156cbef503e036a4918a47acc7fb1acf48d21e30648dd7833d3f9812c12f` |
| clear_air_engine.py | `d3899db6332dcaba804f3fba8616bff13017d50435431afb25d75e48a6ddd2a1` |
| clear_air_memory.py | `49de31e498243da26d98aac77fb0bdd702d07e70a24600d9e7a3bbc3ec1bbf0b` |
| clear_air_ops.py | `44a2aebcb3f69ee6c6ab3994f82517317fcd98cdb96feb27d633bf5d9520a02c` |
| clear_air_validation.py | `07cb99c9b2b83b39f33d094c4e326dc300e3f5e36c1c02ca87e50f7bd0a895da` |

Tests: `tests/test_clear_air.py`, class `Scoring` (4). The recordings are not in this repository.
