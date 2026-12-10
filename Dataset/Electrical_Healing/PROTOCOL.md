# Proposed protocol: testing electrical self-healing of MA / MI PDMS networks

**Status:** proposal. No part of this protocol has been carried out. Thresholds and sample sizes
should be agreed with the supervisor before testing.

## 1. Question and hypothesis

Do MA networks (hydrogen-bond-rich end-groups) recover their **electrical insulating function**
after electrical or mechanical damage, and do MI networks (few hydrogen bonds) fail to?

* H1: after healing, MA films reach a higher fraction of their first breakdown strength than MI films.
* H2: after damage, MA films recover insulation resistance towards the pristine value; MI films do not.

## 2. Specimens

* Materials: MA5, MA25, MI5, MI25, made as in the source study.
* Same film thickness, electrodes and breakdown set-up as the original breakdown tests (IEC 60243-1),
  so first-breakdown values can be compared with the existing data.
* Thickness measured at every test site before testing.

## 3. Experiment A: repeated breakdown at the same site (primary)

1. Measure the first breakdown field E0 at a marked site (ramp rate as in the original tests).
2. Remove the film from the fixture and heal it, unloaded:
   * condition 1: 24 h at 25 °C
   * condition 2: 1 h at 75 °C
   * control: re-test immediately (0 h), which separates healing from simple re-contact
3. Re-test at the same marked site: E1. Repeat for 3 cycles (E2, E3).
4. n ≥ 10 sites per material and condition (10 per group detects a 20-point difference in
   efficiency if the standard deviation is about 15 points; this is an estimate to confirm).
5. Record every value in `electrical_healing_measurements.csv` as `test_type = breakdown`.

Outcome: breakdown healing efficiency η = E_k / E0 per site.

## 4. Experiment B: insulation-resistance recovery

1. Measure DC volume resistance of an intact film (IEC 62631-3-1, fixed voltage, e.g. 100 V, fixed
   electrification time).
2. Damage the film: one breakdown event (Experiment A) or a through-cut, as in the tensile healing tests.
3. Measure resistance immediately (state `damaged`) and after 0.5, 1, 3, 6, 24 and 72 h at 25 °C and 75 °C.
4. n ≥ 3 films per material and condition.

Outcome: recovery fraction r = (log R_t − log R_damaged) / (log R_pristine − log R_damaged).

## 5. Experiment C (optional): dielectric and device checks

* Dielectric spectroscopy (0.1 Hz to 1 MHz) on the healed region versus intact film: a healed region
  with higher low-frequency loss or conductivity has not fully recovered.
* Actuation strain of a dielectric elastomer actuator before a breakdown event and after healing.

## 6. Criteria for claiming electrical self-healing (set before testing)

Electrical self-healing of MA is supported only if **all** hold:

1. Median breakdown healing efficiency of MA is at least 50 % in cycle 1, with the bootstrap 95 % CI
   above the MI control and above the 0 h re-test.
2. MA vs MI efficiency differs with Holm-corrected p < 0.05 (exact Mann-Whitney).
3. MA insulation recovery fraction reaches at least 0.8 within 24 h.

The 50 % and 0.8 thresholds are proposals. For comparison, published silicone and thermoplastic
self-healing dielectric elastomers report breakdown-strength recovery of up to 67 % (see report, section 4.3).

## 7. Analysis

Place the data file in this folder and run `python main.py`. `src/electrical_healing.py` validates
the file and computes all outcomes above.

## 8. Safety

Breakdown tests use kilovolt supplies: interlocked test cell, discharge stick, two-person rule, and
local laboratory high-voltage rules.
