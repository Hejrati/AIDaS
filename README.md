# AIDaS

A desktop application for processing OCT images.

## Quick Start (Windows)

The easiest way to run AIDaS on Windows is to use the release installer:

1. Download `AIDaS-Setup-<version>.exe` from the GitHub Releases page
2. Run the installer, then launch AIDaS from the Start menu
3. **No Python installation required!**

AIDaS checks GitHub for updates every time it opens and prompts when a newer
release is available. Declining an update leaves it available at the next launch.
Automatic check failures do not interrupt users. Use **Help > Check for Updates**
to retry at any time.

## Prerequisites for Running from Source

This document lists what you need before running AIDaS as a Python application.

### 1. Operating System
- Windows 10 version 1903 or newer is recommended for DirectML GPU inference
- Linux and macOS use the ONNX Runtime CPU execution provider

### 2. Python
- Python 3.11 is recommended for the main AIDaS app
- `pip` available for package installation

### 3. System Packages
AIDaS offers both a CustomTkinter-based Modern interface and a Classic interface
modeled on the native AIDaS v1/v2 desktop shell. Both use the same current
workflow and processing backend.

**On Windows:**
- Tkinter is included with Python by default
- No additional system packages needed

**On Ubuntu/Debian, install:**

```bash
sudo apt update
sudo apt install -y python3-tk
```

## 4. Python Dependencies
Install the main AIDaS app and ONNX inference runtime from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Alternatively, create the conda environment from `environment.yml`. This uses
conda only for Python itself; app packages are installed by pip from
`requirements.txt`:

```bash
conda env create -f environment.yml
conda activate aidas
```

## 5. Input Data Requirements

### E2E pre-analysis

Use **E2E pre-analysis** to convert one OCT scan from a Heidelberg CMDb `.e2e`
archive. For an existing `.sdb` file, use the second tab, **Load and Crop .SDB**.
If you select an SDB through **File → Open E2E or SDB...** or paste its path, choose **1 Load and Crop .SDB**
in the on-canvas message to open that file for cropping. **Cancel** keeps your
current E2E selection.

Work from a local folder outside cloud sync. On Windows, AIDaS checks selected
E2E and SDB files and folders for registered sync locations and offline
files. Even a downloaded file inside a detected sync folder needs a separate
local copy. If **Local copy required** appears, download the file if needed,
copy it to a folder on your local disk outside cloud sync, then choose that
copy. Keep related SDB, EDB and crop files together when copying a study.

1. Click the green folder button and choose the folder containing your
   `.e2e` files. The upper list shows the files directly inside that folder.
   AIDaS previews the first file automatically. Click another filename
   to see its series and scans in the lower list.
2. Expand a **Series ID** in the lower list and click an OCT scan. You can
   also move through the scans using the arrows or slider above the canvas.
   The combined preview shows the infrared image above the OCT. You can
   also inspect either image separately.
3. Select **Convert to SDB** and save under a new name, preferably in a
   separate output folder. Existing files are protected. After verification,
   **Convert to SDB** becomes inactive and **Go to Step 1** turns green.
   Select it to open the saved scan for cropping, or choose a different
   scan to convert it.

You can also paste a folder or file path and press **Enter**, or open a
specific file through **File → Open E2E or SDB...**. **Refresh** updates the
file list and reloads the selection. After a restart, press **Enter** or
**Refresh** to reopen the remembered folder and file. **Home** clears
the saved path, both lists and the preview.

The converter copies the original 16-bit OCT, its infrared image, and three
auxiliary image records from the E2E. These must belong to the same series
and use the selected slice or its shared infrared record. Missing or
ambiguous companions prevent conversion. Preview scaling never changes
the exported bytes. The output contains a single scan and omits unrelated
records and other scans in the archive.

AIDaS uses the source IDs, zeroes the reserved directory bytes, verifies
all five image records against the E2E, and reads back the saved file.
An independently exported SDB can have different container bytes even
when all image data is identical.

The supported single-scan layout is based on the four paired exports in
`Examples/E2Es and sdbs`. Run `python -m unittest tests.data.test_e2e_converter`
to check the local pairs when available and the synthetic fixtures.

### Step 1 — Load and Crop .SDB

Choose a folder containing `.sdb` files directly or in nested folders.

Step 1 lists the folders as a work queue. Select an SDB, adjust the crop box
and click **Crop & Scale**. This saves `light.hdr` and `light.img` beside the
source SDB. **Exclude saved outputs** hides completed folders. **Go to Step 2**
sends the verified crops to batch segmentation.

#### How AIDaS checks saved crops

Starting with v3.5.1a2, Step 1 saves a separate `.aidas-crop.json` file, hidden
in Windows Explorer. It records the SDB filename, app version and SHA-256
fingerprints of the SDB and both Light files. The image filenames and formats
stay the same. Keep the record with the images when moving a folder.

For older folders without a record, AIDaS reads `light.hdr` and compares the
pixels in `light.img` with the original SDB. It checks that any duplicated
slices and tripled columns agree before comparing every 16-bit value in the
crop with a rectangular region of the original scan. A unique exact
match counts as **Cropped** and is ready for Step 2. For a multi-scan SDB,
confirm the matching scan with **Continue**. Verification leaves the original
files intact, including any bright pixels in the older crop. AIDaS repeats
the check when it reopens these files.

If **Saved crop not verified for this SDB** appears, check the source file.
An edited pixel, conflicting records, or a crop matching several sources can
prevent verification. AIDaS always checks an existing record and requires its
fingerprints to match. Step 1 leaves the files in place until you choose
**Crop & Scale** to replace them. To keep both versions, copy the SDB into a
separate empty folder and crop it there.

**Go to Step 2** loads only the verified crops from the current Step 1 batch.
Review the selection and choose **Run** as usual. Step 2 checks the crops
again before image selection and segmentation.

If a different batch is already open, **Previous Segmentation Session Detected**
appears on the canvas. **Continue Previous Session** keeps the open images and
edits. **Load New Images** rechecks the new batch, then closes the old session
and discards its unsaved changes. You can also switch using **Go to Step 2**
after choosing to continue.

In the separate Step 2 folder picker, a crop that fails verification appears in
red and cannot be selected. Standalone Analyze pairs in folders with neither
an SDB nor a crop record start unchecked. Select them manually if you intend
to use them.

For supported Heidelberg CMDb files, Step 1 reads the native width, height,
16-bit encoding, and pixel offset. It places the infrared image and auxiliary
strips above the OCT scan and aligns the scan to whole rows before cropping.
The full-view height follows the arranged image and the summary reports both
the view and the native OCT dimensions. A matching `.edb` beside the SDB confirms
the dimensions only when its scan identifiers also match. Missing or mismatched
companions are reported in the summary; `.pdb` is not needed for image dimensions.
Double-click a multi-scan SDB in the sidebar to open its warning over the full
image. Choose a scan under **Scan to analyze** and select the green
**Continue** button to keep all scans visible and crop within the selected
scan. Use the **Crop scan** selector on the canvas to jump to another scan, or
start drawing the crop box directly on it. The warning gives the scan count and
reports any detected horizontal shift.
**Open Read-Only** shows all scans for inspection, and **Cancel** restores the
previous view. A scan with a detected horizontal shift remains read-only.

Step 1 labels shifted OCT and unreadable SDB files in red and multi-scan SDBs
without detected shifts in orange. A multi-scan file with a detected shift shows
both problems in red. Step 1 skips flagged files automatically. If you use
**Continue** on a multi-scan file and save a crop from the selected scan, that
crop goes to Step 2 with the healthy images. **Go to Step 2** is available once
every healthy image has a saved crop and there is at least one crop to analyze.
If several SDBs share a folder, the top-level Light files belong only to the
last image cropped. Finish the batch in the same session to retain all other
crop previews. When multiple crops go to Step 2, each gets its own
`<filename>.crop` output folder with a record referencing its parent SDB.

Opening an image proposes an editable **Auto OCT Region**. Matching EDB ILM/BM
boundaries define a padded retinal envelope. Without usable contours, intensity
changes in the middle and neighboring columns locate the retinal band. Its
upper and lower transitions are followed across the scan to fit a local box
with a small margin; unrelated distant reflections and background changes do
not enlarge it. Analysis works on temporary arrays and does not change imported
or saved pixels. Only constant background columns are removed from the sides.
Uncertain detection retains the whole detected OCT
region, or the whole image when its location cannot be mapped to the manual
view. Check and adjust the box before **Crop & Scale**; proposing a box does not
save or segment the image. The crop menu offers only **Auto OCT Region** and
**Whole Image**. Source reloads, width adjustments, and Undo propose a new box;
ordinary display/zoom changes preserve manual adjustments.

Legacy raw SDB files without a supported native header use the configured manual
import settings. The width, height, offset, and byte-order controls apply to
those files. Recognized native files with invalid headers or incomplete image
blocks report an error. Undo reads the original SDB before removing a saved crop.

After deleting generated outputs, return to Step 1 or refresh its folder list
to process the same SDB again. Missing crop files clear the saved status and
restore the original image for cropping, while unsaved edits are preserved.
Returning or refreshing does not recreate output files; **Crop & Scale** saves
them when requested. The original SDB remains unchanged.

When an SDB opens, Step 1 checks its signed intensity histogram in overlapping
horizontal bands and offers to smooth unusually bright pixels. This check runs
before a crop is selected, including when using **Whole Image**. Corrections
are kept in a working copy through crop and width changes.
An amber notice spans the canvas from its top edge. Choose the green **Fix**
button to replace only the detected pixels with values from nearby unaffected
pixels, or the red **Cancel** button to keep the
current image open. Saved crops are also checked when opened. **Crop & Scale**
checks for additional candidates inside the selected region. Detection uses
the signed 16-bit values saved in the
Analyze output and runs before horizontal pixel replication. Every other
saved pixel value stays exactly the same, and the source SDB is untouched.

Optional sidecar files (if available):
- `.hdr` files with matching names

The main AIDaS workflow (Steps 1–4) saves LIGHT outputs only; it does not
generate DARK images or files. Step 3 preserves the original R thickness export
as `_thickness_vs_distance_from_fovea_LIGHT.txt` and saves its cleaned table as
`_thickness_vs_distance_from_fovea_LIGHT2.xlsx`, without a separate `LIGHT2.txt`.
Step 5 uses the cleaned Excel table for ELM-RPE compilation.

## Step 4 MCP/AR Automatic ROI Detection

Step 4 can automatically process the first 20 intensity profiles with
**Auto-detect ROIs 1-20**. **ROI 21 is deliberately excluded** because its
profile shape differs from the bell-shaped profiles and must always be selected
manually.
These values can be changed and saved under **Settings > Step 4: ROI Analysis**.
Hover the info marker beside any setting for a short
explanation. The values below are the defaults.
The detector uses the anatomical ranges supplied for this workflow rather than
copying one pair of lines to every plot:

- Start is searched in samples **70-90**.
- End is searched in samples **90-110**.
- A maximum must occur strictly between Start and End.
- Sample positions remain 1-based to match the original MATLAB workflow.

For each profile, AIDaS performs these deterministic steps:

1. Replace non-finite samples by linear interpolation.
2. Smooth the profile with the configured Savitzky-Golay window and a fixed
   degree-2 polynomial (nine samples by default).
3. Enumerate local-minimum candidates in the Start and End ranges. The lowest
   sample in a range is retained as a fallback for a flat or boundary minimum.
4. For every valid Start/End pair, locate the strongest internal maximum and
   measure its height above the straight baseline joining the two minima.
5. Fit a quadratic to the selected segment. Its curvature must be negative,
   its vertex must lie inside the selection, and its coefficient of
   determination must be at least `R² = 0.55`.
6. Calculate a confidence score from baseline prominence (32%), rise from the
   Start minimum (16%), fall to the End minimum (16%), quadratic fit (26%), and
   strict-local-minimum evidence (10%). The automatic acceptance threshold is
   66% by default.
7. Compare the detected Start and End positions from ROIs 1-20 with their robust
   medians. A boundary outside three scaled median absolute deviations, with a
   configurable minimum tolerance of six samples by default, is treated as an
   outlier.

High-confidence detections are saved in memory and shown with green checkmarks.
Low-confidence, invalid, or cross-ROI outlier detections are marked **Needs
review** in amber. Their outlines blink while they await review in the grid.
After detection, the enlarged MCP/AR profile editor opens
to the first completed peripheral ROI, starting with ROI 1 when available.
Use **Previous** and **Next** to browse completed peripheral ROIs. If there
are no completed peripheral ROIs, Step 4 stays on the grid.

Double-click a tile marked **Needs review** to open it, including ROI 21.

Check the Start and End lines. Confirm them as shown if they look correct,
or drag either line to adjust it. For ROI 21 and other plots without suggested
boundaries, select the Start and End points on the profile first. Choose
**Confirm and review next** to continue or **Confirm and finish review** for
the final plot. Manual zoom edits use the exact samples you select, and late
detection results preserve manual edits.

The first successful confirmation of the nasal foveola (ROI 21) opens its
matching unfinished Temporal image when available. Confirming the Temporal
foveola for the first time starts **Build Stack**. You can also start the
build manually.

If plots still need review, choose **Review** in the save prompt to open the
next flagged plot. When a partial build is available, you can explicitly save
without the listed unreviewed plots. To exclude a specific ROI, uncheck the box
at the top-left of its tile. Check it again to restore its previous edits.
All ROIs start checked and included.
The grid marks unchecked ROIs **Excluded**.
Exclusions stay with their image when switching tabs. Their Excel cells
remain blank, including for ROI 21, without shifting other ROI rows or
changing ELM-RPE measurements. Build Stack creates `ROI_to_move_stck.tif`,
`MAX_Stack.tif`, and **rr_MCPAR.xlsx** in each processed folder, including both
nasal and temporal folders. The workbook's original **in** worksheet
lists the ROI numbers and shape measurements, with Round in column G. Excluded
ROIs retain their numbered rows with blank measurements. The workbook and TIFF
metadata use the same measured values. Rebuilding replaces the per-folder
workbook after the stack has been saved and validated.

Folder tabs keep fixed names while you work. ROI progress remains visible in
the grid and action controls. Use **Go to temporal** when reviewing a single
nasal/temporal folder pair, or **Go to next image** for a batch, to switch to
another unfinished image while keeping each image's ROI edits. These buttons
are disabled while loading, detecting, or building, or when no target remains.
After a stack finishes saving, **Go to next tab**
is enabled if another folder remains; **Go to Step 5** is enabled when all
selected folders are complete. These actions stay disabled during file writes.

The **Disable automatic line positioning** checkbox sits between the overview
grid and the bottom profile. It starts unchecked, so plot clicks position Start
and End at nearby minima within the existing six-sample window. For a flat
minimum, Start uses the plateau's right edge and End uses its left edge, even
when the plateau extends beyond that search window. These edges are preserved
in the preview and saved ROI. Check it to keep
each line at the selected sample, including in the preview and saved ROI,
without later automatic boundary adjustments. Toggling the checkbox affects
future placements and corrections; it does not move existing lines. The choice
is shared across open file tabs for the session. The explicit **Auto-detect
ROIs 1-20** action remains available.

## Step 5 Excel Compilation

Step 5 searches the selected input folder recursively for Step 4 measurements
inside `nasal` and `temporal` folders, including nested export folders. It uses the
side folders' parent name as the complete subject ID and the subject's parent
name as the group. Group names can be `Control`, `Treatment`, `LE`, `RE`, or any
other folder name; subject names do not need to be numeric.

```text
Input folder
├── Control                                 → Group
│   └── Subject_A                           → Subject ID
│       ├── nasal
│       │   ├── ROI_to_move_stck.tif          → Nasal measurements and plots
│       │   └── MAX_Stack.tif
│       ├── temporal
│       │   └── exports
│       │       ├── ROI_to_move_stck.tif      → Temporal measurements and plots
│       │       └── MAX_Stack.tif
│       ├── Images                          → Ignored: no Step 4 measurements
│       └── Notes                           → Ignored: no Step 4 measurements
└── Treatment                               → Group
    └── Subject_B                           → Subject ID
        ├── nasal
        │   ├── ROI_to_move_stck.tif
        │   └── MAX_Stack.tif
        └── temporal
            ├── ROI_to_move_stck.tif
            └── MAX_Stack.tif
```

Each measurement sheet has an `ID`, `Row`, `Nasal`, and `Temporal` column block
per discovered group. Row numbers restart at 1 for each subject and cover every
measurement: every saved ROI in rrMCP-AR (normally 20 peripheral ROIs plus the
fovea ROI), and 23 in ELM-RPE (24 with the fovea thickness row).
The fovea checkbox controls only the extra ELM-RPE thickness row; the saved
fovea ROI measurement is always retained in rrMCP-AR when present.
IDs retain their full spelling, including leading zeros and suffixes. Subjects
with only one side are included with the other side blank.
Folders without nasal/temporal Step 4 measurements are ignored. Step 3 thickness
and optional fovea extraction continue for the discovered subjects.

The scanner prefers valid measurement records embedded in `ROI_to_move_stck.tif`
(or `.tiff`). The workbook fallback order is `rr_MCPAR.xlsx` from current or older
folders, `Results*.xlsx`, then other compatible `.xlsx` files. Excel lock
files (`~$*`) and thickness workbooks are excluded from Step 4 result discovery.
Legacy workbooks must use the same Step 4 layout (measurements in column G).
Duplicate subject names within the same group label in separate branches cause
a clear error rather than
silently dropping data.

After all selected Step 4 stacks finish saving, Step 5 opens with the measurement
root, output path, and folder tree prepared and creates the final workbook
automatically after the folder scan completes. No extra confirmation or button
press is required. **Go to Step 5** also transfers the measurement root for all
Step 4 tabs; completed results are exported once per completed stack build.
Simply opening Step 5, browsing to a folder, or refreshing the tree does not
start an export. Use **Create Excel File** to rerun an export after changing
the paths or fovea option. Step 5 keeps the selected SDB or subject folder. A handoff from
inside a nasal or temporal folder uses its containing subject. A batch keeps
its shared input root.
The default output
is `rrMCPAR_ELMRPE_ONL.xlsx` in that root; an explicitly chosen output path and
fovea option are preserved. The workbook contains `rrMCP-AR`, `ELM-RPE`, and `Extraction_log`;
the log records each source path and extraction status.

The Step 5 workspace shows an expandable folder-tree canvas for the currently
selected input directory. Step 4 measurement stacks, Excel workbooks, thickness
tables, fovea measurements, and flattened images have distinct icons and
descriptions. Other files are summarized when shown, and folders without recorded
Step 4 results appear as compact rows. Use **Refresh**, **Expand all**, and
**Collapse all** to explore the
tree. Scanning runs in the background and only visible rows are drawn.

**Hide other files** is checked by default, so the tree shows Step 4 measurement
records, compiled workbooks, and their folders. Uncheck it to also see thickness
tables, fovea files, other images, and summaries of other files. Folders without
measurement records are labeled **No recorded Step 4 measurements**. Toggling
this option updates the existing view without scanning the directory again.

Flat result folders are also visualized: measurement results outside `nasal` or
`temporal` folders are marked as lacking a side assignment. This preview does not change
the compiler's folder requirements. The workspace uses a short status message
instead of progress bars or on-screen logs; detailed extraction information
remains in the saved workbook's `Extraction_log` sheet.

## 6. Run the App (From Source)
From the project root:

**On Windows:**
```bash
python run_aidas.py
```

**On Linux/macOS:**
```bash
python run_aidas.py
```

## Send feedback and diagnostic reports

Use the blue speech-bubble button beside **?**, or **Help > Send feedback...**
(available in both interface modes). Describe the problem, review the generated
diagnostics, and optionally select screenshots, sample data, or R workspaces
whose metadata can help describe the problem.
The report contains app/OS/Python/package versions, selected R script hashes,
processing settings, workflow status, recent errors, and optional recent logs.
The default **TXT report** is readable text containing these diagnostics and
sample-file metadata such as file types and sizes. It does not include selected
file contents. Optional **ZIP export** includes explicitly selected files for
local review or an approved file-sharing service.

After reviewing the contents, check the approval box, choose **Save report...**,
and save the default `.txt` report. Choose **Open email draft** to prepare a
message addressed to
`b.hejrati+AIDaSFeedBack@wayne.edu` with subject prefix `[AIDaS Feedback]` and a
report ID. **Attach the saved TXT report manually and send it from your email
app.** If raw samples are needed, save a ZIP, share it through your organization's
approved service, and paste the optional HTTPS sharing link into the feedback
dialog for inclusion in the draft. AIDaS does not upload files, send email, or
attach files automatically; it stores no mailbox credentials. If no default
email app is configured, the address and saved report location remain available
for manual submission.

Mail services can restrict diagnostic data archives: [Gmail's attachment
policy](https://support.google.com/mail/answer/6590?hl=en-GB) lists `.img` files,
including files inside archives. [Microsoft's Outlook attachment
guidance](https://support.microsoft.com/en-us/outlook/blocked-attachments-in-outlook)
describes sharing files through OneDrive or SharePoint links. Delivery remains
subject to the recipient's mail and security policies.

Generated text is scrubbed on a best-effort basis; review it before sharing.
Files selected for ZIP export retain their original contents and may contain
patient details. Archive filenames are anonymized while matching Analyze
`.hdr`/`.img` pairs keep matching stems. ZIP samples are limited to 10 MB total;
reports are limited to 15 MB. Larger datasets require a separate approved
transfer. Existing data are unchanged.
Uncaught errors and error dialogs are recorded locally in bounded logs under
`~/.aidas/diagnostics` for inclusion in future reports.

## OCT Retinal Layer Segmenter

AIDaS includes an OCT retinal layer segmenter in `OCT Segmenter/AI_ForAIDAS`.
It performs automated segmentation of 6 retinal layer boundaries in OCT images,
with optional foveal centre marking, and supports Analyze 7.5 `.img`/`.hdr`
input and output files.

### Installation

The installed Step 2 segmenter uses the ONNX model and is fully covered by the
single application requirements file:

```bash
python -m pip install -r requirements.txt
```

Or create the complete Conda environment:

```bash
conda env create -f environment.yml
conda activate aidas
```

The legacy model-training and ONNX-export scripts are developer tools, not
parts of the installed application. Install their large optional dependencies
only on a machine used to retrain or export the model:

```bash
python -m pip install torch onnx
```

Then launch the segmenter:

```bash
cd "OCT Segmenter/AI_ForAIDAS"
python app.py
```

You can also double-click `OCT Segmenter.bat` if using the packaged launcher.

### File Overview

| File | Purpose |
|------|---------|
| `app.py` | One-click GUI: segment, batch segment, gather data, retrain |
| `train.py` | Train the 6-boundary U-Net model |
| `segment_img_via_tiff.py` | Core inference pipeline for `.img` files |
| `segment.py` | Inference for TIFF files |
| `segment_analyze.py` | Alternative direct `.img` inference without TIFF round-trip |
| `gather_training_data.py` | Collect annotated `.img` pairs into the training folder |
| `backup/` | Clean copies of `train.py` and `segment.py` before modifications |

### Segmenter GUI

**Run Segmentation**
- Browse to a single `.img` file
- An image viewer opens; drag the yellow vertical line to the foveal centre, then click Confirm or Skip
- Output is saved as `<name>_segmented.img` and `<name>_segmented.hdr` next to the input

**Batch Segment Folder**
- Pick a folder; the app scans all subfolders for files named exactly `Light.img` or `Dark.img`
- For each file, the image picker appears for vertical-line placement
- Output is saved as `Light_MARKED.img` / `Dark_MARKED.img` next to each original

**Gather Training Data**
- Pick a source folder; the app scans recursively for raw and MARKED `.img` pairs
- Copies and renames them into `test/gathered_data/` as `scan_001`, `scan_002`, and so on
- Safe to run multiple times; new files are appended and existing files are not overwritten

**Retrain Models**
- Retrains the boundary model (`model_img.pth`, 60 epochs)
- Run after gathering more training data
- Progress appears in the log area

### Training Data

Annotated pairs live in:

```text
test/gathered_data/
  scan_001.img / scan_001.hdr
  scan_001_MARKED.img / scan_001_MARKED.hdr
  scan_002.img / ...
```

Boundary encoding in MARKED files:

| Pixel value | Boundary |
|-------------|----------|
| 255 | ILM, top, thick |
| 254 | NFL/GCL, thick |
| 253 | IPL/INL |
| 252 | INL/OPL |
| 250 | IS/OS |
| 249 | RPE, bottom |
| 243 | Vertical reference line, foveal centre |

### Boundary Model

`train.py` trains a fully-convolutional U-Net.

- Input: `(1, H, W)` grayscale OCT slice, any resolution
- Output: `(6, H, W)` per-boundary heatmap logits
- Features: `(32, 64, 128, 256)`, roughly 1.9M parameters
- Padding: input padded to multiple of 16, output cropped back to original size
- Loss: soft cross-entropy between predicted column-wise softmax and Gaussian soft labels
- Boundary y-coordinates extracted via soft-argmax
- Optimizer: Adam, lr=1e-3, ReduceLROnPlateau
- Best checkpoint saved based on validation loss
- The installed app runs `model_img.onnx`; `model_img.pth` remains the training checkpoint

```bash
python train.py --epochs 60 --save-path model_img.pth
```

Key arguments: `--epochs`, `--lr`, `--save-path`, `--data-dir`

After training, export and verify the checkpoint from the repository root:

```bash
python tools/export_segmentation_onnx.py
```

On a Windows development computer, use `--verify-provider dml` to compare the
export against PyTorch while executing the ONNX graph through DirectML.

### Inference Pipeline

`segment_img_via_tiff.py` processes each slice of an Analyze `.img` file:

1. Load int16 slice, offset to uint16, and save as a temp TIFF
2. Load TIFF with `load_image()`, normalize to `[0, 1]`, and run U-Net
3. Convert the raw slice to uint8 background using `save_overlay()`
4. Draw 6 boundary lines using PIL ImageDraw at exact pixel values, 249 through 255
5. Draw the vertical line at the user-specified column with value 243
6. Stack all slices and write uint8 Analyze `.img` and `.hdr` files
7. Save boundary y-coordinates as CSV

```bash
python segment_img_via_tiff.py test/Light.img --model model_img.pth
```

Key arguments: `--model`, `--no-csv`

Output files are saved next to the input:

- `Light_segmented.img` and `Light_segmented.hdr`: uint8 Analyze files with boundaries overlaid
- `Light_pred_boundaries.csv`: boundary y-coordinates per column per slice

### Data Gathering

Standalone script, also accessible from the GUI:

```bash
python gather_training_data.py
```

- Opens two folder pickers: source and destination
- Finds every `name.img` that has a matching `name_MARKED.img` in the same subfolder
- Copies both files plus their `.hdr` files, numbered sequentially from where the last run left off
- Safe to run on another computer; only Python standard library and tkinter are required

### Models

| File | Description |
|------|-------------|
| `model.pth` | Original model trained on TIFF images |
| `model_img.pth` | Current boundary model trained on `.img` data |
| `model_img.onnx` | Exported runtime model bundled with AIDaS |
| `model_img_baseline.pth` | Saved baseline before further modifications |

### Segmenter Folder Structure

```text
OCT Segmenter/AI_ForAIDAS/
  app.py                    GUI application
  train.py                  Boundary model training
  segment_img_via_tiff.py   Main inference script
  segment.py                TIFF inference
  segment_analyze.py        Direct .img inference
  gather_training_data.py   Data collection utility
  model_img.pth             Trained boundary model
  model_img.onnx            Exported model used by installed AIDaS
  model_img_baseline.pth    Baseline boundary model
  model.pth                 Original TIFF-trained model
  test/
    gathered_data/          Training pairs
    Light.img / Light.hdr   Test images
  AI training set/          Original TIFF training data
  backup/                   Pre-modification copies
  README.md                 Segmenter-specific README
```

### Segmenter Tips

- More data improves accuracy; aim for 100+ unique annotated `.img` files for reliable boundary detection
- Retrain after each new batch of data using the Retrain button
- The vertical line is user-placed; drag it to the foveal pit in the image picker
- Arrow keys nudge the vertical line 1 px; Shift+arrow nudges 10 px
- Both slices per `.img` file are identical, so only slice 0 is used for training
- Backups are in `backup/` if you need to restore the original scripts

## Application Package Structure

Runtime Python code is grouped by responsibility under `aidas/`:

```text
aidas/
|-- app.py                 Application composition and main window
|-- ai/                    Runtime inference and isolated AI worker
|-- canvas/                Reusable image display and annotation canvas
|-- core/                  Preferences and single-instance lifecycle
|-- services/              Update discovery, download, installation, and update UI
|-- steps/                 Optional E2E pre-analysis and five OCT workflow screens
|-- ui/                    Centralized theme, appearance, and shared UI components
`-- utils/                 Shared filesystem, image, I/O, logging, and UI helpers
```

The **View > Interface** menu and **Settings > General** let users choose
**Modern** or **Classic**. **System**, **Light**, and **Dark** remain in that
same interface menu and are enabled only while Modern is selected. Classic
restores the native title/menu bars, visible workflow tabs, compact status bar,
flat controls, and the original fixed-light v2 palette. The saved Modern
appearance is retained while Classic is active. Interface changes take effect
immediately while retaining the open archive and active workflow.

Both modes instantiate the same workflow classes and callbacks. Shared colors,
spacing, typography, and component styling live under `aidas/ui/`, so visual
changes remain separate from workflow backends. Keep new UI styling in that
package and reuse its components throughout the application.
PyInstaller collects CustomTkinter's packaged theme and font data through
`AIDaS.spec`; preserve that collection when changing the release configuration.

`OCT Segmenter/AI_ForAIDAS/` remains a separate developer workspace for model
training and experimentation. The installed application uses the ONNX runtime
adapter in `aidas/ai/`, while PyInstaller bundles only the exported model from
that workspace. PyTorch and the `.pth` checkpoint are not included in releases.

### Step 2 GPU inference

On Windows, `onnxruntime-directml` allows the same ONNX model to run on recent
AMD, NVIDIA, and Intel DirectX 12 GPUs without CUDA or ROCm. Step 2 automatically
selects `DmlExecutionProvider` on adapter 0. `CPUExecutionProvider` is always
configured as the fallback, and AIDaS retries on CPU if DirectML cannot initialize
or execute the graph. The selected provider and any fallback reason are written
to the Step 2 segmentation log. A batch keeps one isolated worker process and
one optimized model session alive, so the executable and model are not reloaded
for every image.

DirectML remains supported by ONNX Runtime, although new Windows execution-provider
development is moving to WinML. The provider selection is isolated in
`aidas/ai/inference.py` so WinML-registered providers can be added later without
changing the model or Step 2. See the [ONNX Runtime DirectML documentation](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html).

Startup uses a live Tkinter splash window with status messages for module loading
and construction of each workflow step. No splash screenshot is generated or
stored. The Windows release uses PyInstaller's one-directory layout so the
application does not need to unpack a large archive on every launch.

## Building the Windows Executable

To create a standalone Windows build, use a clean virtual environment so Conda
or per-user packages cannot leak into the release. The dependency list includes
PyInstaller and its required Windows compatibility package, `pywin32-ctypes`:

```powershell
python -m venv .venv-release
.\.venv-release\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-release\Scripts\python.exe -m unittest discover -s tests -t . -v
.\.venv-release\Scripts\python.exe -m PyInstaller AIDaS.spec --clean --noconfirm
```

See [tests/README.md](tests/README.md) for the test layout, focused runs, and
optional GUI and R integration requirements.
Before creating a release tag, follow the
[validated release procedure](release_tools/README.md). Main pushes and pull
requests run the complete Windows test, executable, and installer checks; a
tagged release requires a successful check of that exact commit on main.

The build is created at `dist/AIDaS/`, with the launch executable at
`dist/AIDaS/AIDaS.exe`. The spec requires and bundles every Python runtime
package from `requirements.txt`, along with the app assets, release `.R` scripts,
AI_ForAIDAS `.onnx` model, and ONNX Runtime DirectML provider libraries. It
explicitly excludes the development-only PyTorch package. Users receive this
complete directory through the installer and do not need to install Python
packages, copy R scripts or model/data files, install CUDA/ROCm, or create a
separate conda environment.

Step 3 still requires the R interpreter and its required R packages. The app's
**Setup R and Packages** wizard detects or installs those runtime dependencies;
the workflow `.R` files are bundled with the application automatically.
**Settings > Step 3: R Scripts** selects the main and output processing scripts.
Both use their bundled **Optimized deeper layers** pair by default. Original,
Optimized, and Custom remain available for explicit selection. Custom scripts
can be added through each selector and are copied to the
user's persistent AIDaS script library for reuse in later sessions.

The bundled Original scripts retain their legacy standalone behavior, including
DARK exports when run directly with their legacy defaults. AIDaS launches its
Step 3 scripts with `AIDAS_LIGHT_ONLY=1` to request LIGHT-only app outputs.

The default **Optimized deeper layers** choice uses separate main and output
scripts named `RAW_OCT_PROCESSING_2023_09SEP-05_WSU_optimized_deep_layers.R` and
`more_outputs_afterRAW_OCT_PROCESSING_2022_11NOV_27_WSU_noHypoDenseBand_EA edited_optimized_deep_layers.R`.
Select that choice for both scripts. Original and Optimized retain their existing
six-boundary behavior.

The deeper-layer variant preserves the RPE, OLM, ONL/OPL, and INL/IPL calculation
paths and foveal analysis. It retains the vitreous/retina boundary internally for
shared corrections, while skipping GCL/RNFL detection, correction, smoothing,
and dependent sampling. Outputs keep the existing 90-depth layout, coordinates,
and eight thickness columns; omitted superficial results and `Summed_layers`
are marked `NA`. Step 5's ELM-RPE measurements keep their original columns.
The numerical workspace records missing depths as missing values. Normalized
Analyze images can zero-fill those depths for display; those zeros are not
measured brightness.
Use the saved numerical workspace as the precision reference. Masking omitted
table values can change R's text formatting and rounding without changing the
retained unrounded calculations. The cleaned LIGHT2 Excel table retains values
parsed from the original R text export, so Step 5 measurements can reflect that
rounding difference.

When the new main script is selected, AIDaS launches it with
`AIDAS_STEP3_DEEP_ONLY=1` and requires its matching output script. Standalone R
runs of the new main script default to full processing (`AIDAS_STEP3_DEEP_ONLY=0`);
set the variable to `1` to enable deeper-layer processing.

Bundled Optimized and Optimized deeper layers pairs render their final border
previews once, using raster rendering with the original boundary coordinates.
Standalone scripts retain their default rendering unless
`AIDAS_STEP3_RASTER=1` is set. These optimized scripts do not export the redundant
`step3_r_arrays` directory or implicit `Rplots.pdf` files. The batch screen shows
a live `Elapsed: HH:MM:SS` counter in the bottom status panel beside the green
indicator while Step 3 is selected, and retains the total elapsed time after
completion, failure, or cancellation.

Batch Step 3 runs each R process without interactive standard input. The batch
selection panel provides a second-script schedule. The first script always runs
across folders in parallel using **Batch Size**. In the default parallel mode,
each worker starts the second script as soon as its folder finishes the first
script. In sequential mode, all first-script jobs finish before the second
script runs for one folder at a time. R scripts do not have an automatic
timeout. The progress panel provides **Cancel Batch**, which stops active R
process trees and identifies cancelled folders separately from script failures.
Run details are retained in the Step 3 logs.

Step 2 model segmentation remains available while a Step 3 R batch is running.
The two steps share the logical cores available to the AIDaS process: every
active Step 3 folder job reserves one core, and Step 2 automatically uses the
remaining cores minus one for CPU fallback, with a minimum of one core. Its
fallback CPU count has no manual selector. If all cores are busy, AIDaS warns
before Step 2 shares a busy core. Step 2 also reports DirectML GPU compatibility
and the provider actually selected by its isolated AI worker. A Step 2 handoff
made during an R batch is queued and opens after that batch finishes. Step 2 may
save unrelated folders at the same time, but AIDaS blocks saves into a folder
actively being read by Step 3 to avoid replacing Analyze inputs midway through
an R run.

Do not use a minimal PyInstaller command for release builds; it does not include
the model/data files or the reliable one-directory layout defined in
`AIDaS.spec`.

### Build with Spec File (Recommended)

Build from `AIDaS.spec` so app name, icon, bundled assets, ONNX model, and
DirectML provider DLLs stay consistent:

```bash
python -m PyInstaller AIDaS.spec --clean
```

### Troubleshooting: `pyinstaller` not recognized (Windows PowerShell)

If you see this error:

```text
pyinstaller : The term 'pyinstaller' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

PyInstaller is usually installed, but its script path is not on your `PATH`.
Use the module form instead:

```bash
python -m PyInstaller AIDaS.spec --clean
```

### Troubleshooting: PyInstaller cannot import `pywintypes` or `win32api`

This error means `pywin32-ctypes`, a PyInstaller dependency on Windows, is
missing from the Python environment that runs the build. Activate the intended
environment and reinstall the complete project requirements with the same
Python interpreter:

```powershell
conda activate aidas
python -m pip install -r requirements.txt
python -c "from win32ctypes.pywin32 import pywintypes, win32api; print('pywin32-ctypes OK')"
python -m PyInstaller AIDaS.spec --clean
```

Use `python -m pip` rather than a standalone `pip` command so installation and
the PyInstaller build use the same interpreter.

## Acknowledgments

Thank you to the [eyepy contributors](https://github.com/MedVisBonn/eyepy) for
publishing their Heidelberg E2E reader. AIDaS uses its retinal layer identifiers
for the ILM and Bruch’s membrane contours when reading matching EDB metadata.
See the [upstream E2E reader](https://github.com/MedVisBonn/eyepy/blob/master/src/eyepy/io/he/e2e_reader.py).

## License

Copyright © 2026 Machine Vision and Pattern Recognition Lab, Wayne State University.

AIDaS is free software licensed under the [GNU Affero General Public License,
version 3 or later](LICENSE) (`AGPL-3.0-or-later`). You may use, study, modify,
and redistribute it under the terms of that license. Distributed versions must
preserve the license notices and provide the corresponding source code as
required by the AGPL.

