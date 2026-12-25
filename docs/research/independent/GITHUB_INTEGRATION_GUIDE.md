# GitHub integration guide

This guide puts the study on **new, separate research branches**. It never overwrites, rebases or merges an existing research branch. Nothing has been pushed for you.

| Repository | Exact base commit | Existing branch it comes from | New branch to create |
|---|---|---|---|
| `Twadhu/NeuroCore` | `d4efad668c08187590be338da40b71bea06e7530` | `research/p8.2-physical-observability` | `research/independent-anchored-diagnosis` |
| `Twadhu/PulseTech` | `8246085b2e4ac8978a44e77297030b1abdbf66bf` | `research/p8.3-active-intelligence` | `research/independent-anchored-diagnosis` |

You need Git and Python 3.10 or later. No C compiler is needed. Commands work in PowerShell and in bash unless a step shows both.

**Do NeuroCore first.** The PulseTech code imports `neurocore.anchored`, which only exists after the NeuroCore patch.

## 1. Extract the files

Make an empty work folder, put `NeuroCore_Independent_Research_Code.zip` in it, and open a terminal there.

PowerShell:

```powershell
Expand-Archive NeuroCore_Independent_Research_Code.zip -DestinationPath .
```

bash:

```bash
unzip NeuroCore_Independent_Research_Code.zip
```

## 2. Create independent research branches

Use fresh clones, so your current working copies stay untouched. `core.autocrlf=false` stops Windows from changing line endings, which can make a patch fail.

```bash
git clone -c core.autocrlf=false https://github.com/Twadhu/NeuroCore.git
```

```bash
git clone -c core.autocrlf=false https://github.com/Twadhu/PulseTech.git
```

```bash
git -C NeuroCore switch --no-track -c research/independent-anchored-diagnosis d4efad668c08187590be338da40b71bea06e7530
```

```bash
git -C PulseTech switch --no-track -c research/independent-anchored-diagnosis 8246085b2e4ac8978a44e77297030b1abdbf66bf
```

Your folder now holds `NeuroCore`, `PulseTech` and `NeuroCore_Independent_Research_Code` side by side.

**Choose step 3 or step 4, not both.** They give the same result. Step 4 is safer because Git checks the base.

## 3. Option A: copy the files

PowerShell:

```powershell
Copy-Item NeuroCore_Independent_Research_Code\neurocore_files\* NeuroCore -Recurse -Force
```

```powershell
Copy-Item NeuroCore_Independent_Research_Code\pulsetech_files\* PulseTech -Recurse -Force
```

bash:

```bash
cp -r NeuroCore_Independent_Research_Code/neurocore_files/. NeuroCore/
```

```bash
cp -r NeuroCore_Independent_Research_Code/pulsetech_files/. PulseTech/
```

This replaces one existing file, `PulseTech/src/machinepulse/industrial/p8_2_information.py`. Only do it on the exact base commit above. Every other file is new. `MANIFEST.md` lists each destination path.

## 4. Option B (recommended): apply the patches

Check first. No output means the patch fits.

```bash
git -C NeuroCore apply --check ../NeuroCore_Independent_Research_Code/patches/neurocore.patch
```

```bash
git -C PulseTech apply --check ../NeuroCore_Independent_Research_Code/patches/pulsetech.patch
```

Then apply:

```bash
git -C NeuroCore apply --index ../NeuroCore_Independent_Research_Code/patches/neurocore.patch
```

```bash
git -C PulseTech apply --index ../NeuroCore_Independent_Research_Code/patches/pulsetech.patch
```

If a check fails, stop. Confirm that `git -C PulseTech rev-parse HEAD` prints the base commit above.

## 5. Install dependencies

PowerShell:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

bash:

```bash
python3 -m venv .venv && . .venv/bin/activate
```

Both:

```bash
python -m pip install -r NeuroCore_Independent_Research_Code/requirements.txt
```

**Do not run a plain `pip install -e PulseTech`.** Its `pyproject.toml` pins an older NeuroCore commit, which would hide the new module. Install the two folders like this instead:

```bash
python -m pip install -e ./NeuroCore
```

```bash
python -m pip install --no-deps -e ./PulseTech
```

## 6. Run the experiments

Run these inside the `PulseTech` folder. Results go to new files, so the stored reports stay as they are.

```bash
python experiments/independent/oscillator_benchmark.py --seeds 20011,20012,20013,20014,20015,20016,20017,20018 --output my_oscillator.json
```

```bash
python experiments/independent/motor_benchmark.py --phase holdout --seeds 30011,30012,30013,30014,30015,30016,30017,30018 --output my_motor.json
```

Other parts, one at a time: `long`, `sizes`, `sensors`, `precision`, `absorption`.

```bash
python experiments/independent/motor_extras.py --part sensors --output my_sensors.json
```

Do not run `motor_benchmark.py --phase development` unless you mean to choose new baseline thresholds. After any change to settings or thresholds, use new held-out seeds. The seeds above are now spent.

The P11 check needs the P11 branch and is optional. `docs/INDEPENDENT_ANCHORED_STUDY.md` in PulseTech describes it.

## 7. Run the tests

Inside `NeuroCore`:

```bash
python -m pytest -q
```

Expected: 79 passed, 1 xfailed.

Inside `PulseTech`:

```bash
python -m pytest -q
```

Expected in our Linux container: 90 passed, 1 skipped, 1 failed. The failure is `test_gazebo_command_is_fixed_and_uses_dedicated_domain`. It fails the same way on the untouched base commit, so it is not caused by this patch. It may behave differently on your machine.

## 8. Verify reproducibility

From the work folder:

```bash
python NeuroCore_Independent_Research_Code/tools/verify_reproduction.py --neurocore NeuroCore --pulsetech PulseTech
```

This runs the new tests and one held-out seed of each study, then compares every number with the stored results. The last line should be `Reproduced.` It was tested on Linux only. Another operating system or numpy version can cause small rounding differences; if you see tiny ones, retry with `--tolerance 1e-3` and look at any that remain.

## 9. Commit

Look at what will be committed, then commit in each repository.

```bash
git -C NeuroCore add src/neurocore/anchored.py tests/test_anchored.py
```

```bash
git -C NeuroCore commit -m "Add anchored latent diagnosis core and tests"
```

```bash
git -C PulseTech add src/machinepulse/anchored src/machinepulse/industrial/p8_2_information.py experiments/independent configs/independent_motor_thresholds.json reports/independent docs/INDEPENDENT_ANCHORED_STUDY.md tests/test_anchored_study.py
```

```bash
git -C PulseTech commit -m "Add independent anchored diagnosis study"
```

## 10. Create draft pull requests manually

Push only the new branches. Never use `--force`.

```bash
git -C NeuroCore push -u origin research/independent-anchored-diagnosis
```

```bash
git -C PulseTech push -u origin research/independent-anchored-diagnosis
```

On GitHub, in each repository:

1. Open **Pull requests**, then **New pull request**.
2. Set **base** to the existing branch in the table at the top, not `main`. The diff then shows only this study.
3. Set **compare** to `research/independent-anchored-diagnosis`.
4. Check the file count: 2 files in NeuroCore, and the number in `MANIFEST.md` for PulseTech.
5. Open the arrow beside **Create pull request** and choose **Create draft pull request**.

Say in both descriptions that the evidence is simulation only and the decision is **Partial advance**. In the PulseTech one, link the NeuroCore pull request as a dependency. Leave both as drafts until the bench-motor test in section 15 of the report is done.

If you later want PulseTech to install the new NeuroCore by itself, change the pinned commit in `pyproject.toml` in a separate pull request, after the NeuroCore work is accepted.
